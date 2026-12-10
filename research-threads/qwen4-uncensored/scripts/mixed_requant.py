"""Assemble a mixed-precision arm by replacing quantized tensors of a base checkpoint. CPU only.

    python -I mixed_requant.py BASE OUT --bf16 BF16_DIR --set 'REGEX:BITS:GROUP' [--set 'REGEX:BITS:GROUP:DONOR_DIR' ...]
    python -I mixed_requant.py BASE --check 'REGEX' --bf16 BF16_DIR      # reproduction check, writes nothing

A target is a quantized tensor of BASE (one with `.scales`) whose path matches REGEX. Without a donor it is requantized
from the BF16 source by round-to-nearest affine (mx.quantize), which is what the quantizer does for the n-gram table and
`lm_head`. With a donor directory the three arrays are copied from the donor checkpoint (a build of the same quantizer
with a different plan) and the donor's bits and group must equal BITS and GROUP. Shards without a target are symlinked, so
an arm costs only the rewritten shards. Every other tensor of a rewritten shard is kept as loaded and checked equal to
BASE after writing. Never reads quantized weights as a quantization input: the donor path copies codes, it does not requantize them.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)


def bf16_key(prefix):
    if prefix == "language_model.lm_head":
        return "lm_head.weight"
    if prefix.startswith("language_model.model."):
        name = re.sub(r"\.shards\.(\d+)$", r".shard_\1", prefix[len("language_model.model."):])
        return "model.language_model." + name + ".weight"
    raise ValueError(f"no BF16 name rule for {prefix}")


def expert_key(prefix):
    """(BF16 tensor name, row slice) of a routed-expert projection, or None. gate_up_proj is [gate; up] along rows."""
    m = re.fullmatch(r"language_model\.model\.layers\.(\d+)\.mlp\.switch_mlp\.(gate|up|down)_proj", prefix)
    if not m:
        return None
    layer, proj = m.groups()
    base = f"model.language_model.layers.{layer}.mlp.experts."
    if proj == "down":
        return base + "down_proj", None
    return base + "gate_up_proj", (0, 512) if proj == "gate" else (512, 1024)


def targets_of(wm, rx):
    return sorted(k[: -len(".scales")] for k in wm if k.endswith(".scales") and rx.search(k[: -len(".scales")]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--bf16", type=Path, required=True)
    p.add_argument("--set", action="append", default=[], dest="sets")
    p.add_argument("--check", help="regex; requantize at the base's own bits and compare, write nothing")
    a = p.parse_args()

    cfg = json.loads((a.base / "config.json").read_text())
    qcfg = cfg.get("quantization_config") or cfg["quantization"]
    idx = json.loads((a.base / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    bwm = json.loads((a.bf16 / "model.safetensors.index.json").read_text())["weight_map"]

    def fresh(t, bits, group):
        ek = expert_key(t)
        if ek:
            k, rows = ek
            w = mx.load(str(a.bf16 / bwm[k]))[k]
            w = w if rows is None else w[:, rows[0]:rows[1]]
        else:
            k = bf16_key(t)
            w = mx.load(str(a.bf16 / bwm[k]))[k]
        return mx.quantize(w, group_size=group, bits=bits, mode="affine")

    if a.check:
        for t in targets_of(wm, re.compile(a.check)):
            c = qcfg.get(t, {"bits": qcfg["bits"], "group_size": qcfg["group_size"]})
            ref = mx.load(str(a.base / wm[t + ".weight"]))
            got = fresh(t, c["bits"], c["group_size"])
            same = [bool(mx.array_equal(g, ref[f"{t}.{n}"])) for g, n in zip(got, ("weight", "scales", "biases"))]
            ek = expert_key(t)
            k = ek[0] if ek else bf16_key(t)
            w = mx.load(str(a.bf16 / bwm[k]))[k].astype(mx.float32)
            err = lambda q, s, b: float(mx.sqrt(mx.mean((mx.dequantize(q, s, b, group_size=c["group_size"], bits=c["bits"]).astype(mx.float32) - w) ** 2) / mx.mean(w ** 2)))
            res = {"bit_identical": all(same), "codes_equal_frac": float(mx.mean((got[0] == ref[f"{t}.weight"]).astype(mx.float32))),
                   "rel_err_rtn": err(*got), "rel_err_base": err(*(ref[f"{t}.{n}"] for n in ("weight", "scales", "biases")))}
            print(json.dumps({"tensor": t, **c, **res}), flush=True)
        return

    plan = {}  # tensor path -> (bits, group, donor or None)
    for s in a.sets:
        rx, bits, group, *donor = s.split(":")
        hit = targets_of(wm, re.compile(rx))
        if not hit:
            raise SystemExit(f"no quantized tensor matches {rx}")
        for t in hit:
            plan[t] = (int(bits), int(group), Path(donor[0]) if donor else None)
    by_shard = {}
    for t in plan:
        by_shard.setdefault(wm[t + ".weight"], []).append(t)

    a.out.mkdir(parents=True, exist_ok=False)
    for f in sorted(a.base.iterdir()):
        if f.name in ("config.json", "model.safetensors.index.json") or f.name in by_shard:
            continue
        (a.out / f.name).symlink_to(f.resolve()) if f.suffix == ".safetensors" or f.is_dir() else shutil.copy2(f, a.out / f.name)
    donors = {}
    for shard, ts in sorted(by_shard.items()):
        arrays, meta = mx.load(str(a.base / shard), return_metadata=True)
        for t in ts:
            bits, group, donor = plan[t]
            if donor is None:
                parts = fresh(t, bits, group)
            else:
                if donor not in donors:
                    dcfg = json.loads((donor / "config.json").read_text())
                    donors[donor] = (dcfg.get("quantization_config") or dcfg["quantization"],
                                     json.loads((donor / "model.safetensors.index.json").read_text())["weight_map"])
                dq, dwm = donors[donor]
                dc = dq.get(t, {"bits": dq["bits"], "group_size": dq["group_size"]})
                assert (dc["bits"], dc["group_size"]) == (bits, group), (t, dc)
                d = mx.load(str(donor / dwm[t + ".weight"]))
                parts = [d[f"{t}.{n}"] for n in ("weight", "scales", "biases")]
            for n, arr in zip(("weight", "scales", "biases"), parts):
                arrays[f"{t}.{n}"] = arr
        mx.save_safetensors(str(a.out / shard), arrays, metadata=meta)
        print(shard, "rewrote", len(ts), flush=True)
    for key in ("quantization", "quantization_config"):
        if key in cfg:
            for t, (bits, group, _) in plan.items():
                cfg[key][t] = {"bits": bits, "group_size": group, "mode": "affine"}
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2))
    idx.setdefault("metadata", {})["total_size"] = sum((a.out / s).stat().st_size for s in set(wm.values()))
    (a.out / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))

    for shard, ts in sorted(by_shard.items()):
        got, ref = mx.load(str(a.out / shard)), mx.load(str(a.base / shard))
        assert set(got) == set(ref), shard
        for name, arr in got.items():
            if name.rsplit(".", 1)[0] not in plan:
                assert arr.dtype == ref[name].dtype and mx.array_equal(arr, ref[name]), name
    print(json.dumps({"targets": len(plan), "rewritten_shards": len(by_shard), "out": a.out.name}))


if __name__ == "__main__":
    main()
