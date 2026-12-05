"""Copy a quantized Qwen4 checkpoint, re-quantizing only the quantized tensors whose path
(tensor name without `.weight`) matches a regex, from the BF16 source, with round-to-nearest affine (mx.quantize).

    python -I requant_tensors.py BASE BF16 OUT --match REGEX --bits N [--group 64]

Shards holding no target tensor are hard-linked (same volume) and other files copied,
so an arm costs only the rewritten shards. Rewritten shards keep every non-target array
as loaded (load/save is lossless). After writing, every tensor of OUT is checked: targets
must equal a fresh quantize of the BF16 weight, everything else must equal BASE.
Runs on the CPU; never needs the GPU.
"""
import argparse
import json
import os
import re
import shutil
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)


def bf16_key(prefix):
    """Quant-config path of the oQ checkpoint -> tensor name in the official BF16 one."""
    if prefix == "language_model.lm_head":
        return "lm_head.weight"
    if prefix.startswith("language_model.model."):
        # the BF16 n-gram table names its shards `shard_N`, the oQ checkpoint `shards.N`
        name = re.sub(r"\.shards\.(\d+)$", r".shard_\1", prefix[len("language_model.model."):])
        return "model.language_model." + name + ".weight"
    raise ValueError(f"no BF16 name rule for {prefix}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("bf16", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--match", required=True)
    p.add_argument("--bits", type=int, required=True)
    p.add_argument("--group", type=int, default=64)
    a = p.parse_args()

    cfg = json.loads((a.base / "config.json").read_text())
    rx = re.compile(a.match)
    idx = json.loads((a.base / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    # Quantized tensors are those with scales; a tensor at the checkpoint's default bits has no
    # per-path config entry, so select from the index rather than from the config.
    targets = sorted(k[: -len(".scales")] for k in wm if k.endswith(".scales") and rx.search(k[: -len(".scales")]))
    if not targets:
        raise SystemExit("no quantized tensor matches")
    bwm = json.loads((a.bf16 / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard = {}
    for t in targets:
        by_shard.setdefault(wm[t + ".weight"], []).append(t)

    def fresh(t):
        k = bf16_key(t)
        w = mx.load(str(a.bf16 / bwm[k]))[k]
        return mx.quantize(w, group_size=a.group, bits=a.bits, mode="affine")

    a.out.mkdir(parents=True, exist_ok=False)
    for f in sorted(a.base.iterdir()):
        dst = a.out / f.name
        if f.suffix == ".safetensors" and f.name not in by_shard:
            os.link(f, dst)
        elif f.suffix != ".safetensors" and f.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy2(f, dst)
    for shard, ts in sorted(by_shard.items()):
        arrays, meta = mx.load(str(a.base / shard), return_metadata=True)
        for t in ts:
            arrays[t + ".weight"], arrays[t + ".scales"], arrays[t + ".biases"] = fresh(t)
        mx.save_safetensors(str(a.out / shard), arrays, metadata=meta)
        print(shard, "rewrote", len(ts), flush=True)
    for key in ("quantization", "quantization_config"):
        if key in cfg:
            for t in targets:
                cfg[key][t] = {"bits": a.bits, "group_size": a.group, "mode": "affine"}
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2))
    idx.setdefault("metadata", {})["total_size"] = sum(
        (a.out / s).stat().st_size for s in set(wm.values()))
    (a.out / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))

    # Self-check: targets equal a fresh quantize; every other tensor equals the base.
    tset = set(targets)
    for shard in sorted(by_shard):
        got, ref = mx.load(str(a.out / shard)), mx.load(str(a.base / shard))
        assert set(got) == set(ref), shard
        for name, arr in got.items():
            prefix = name.rsplit(".", 1)[0]
            if prefix in tset:
                continue
            assert arr.dtype == ref[name].dtype and mx.array_equal(arr, ref[name]), name
        for t in by_shard[shard]:
            for part, exp in zip(("weight", "scales", "biases"), fresh(t)):
                assert mx.array_equal(got[f"{t}.{part}"], exp), (t, part)
    print(json.dumps({"targets": len(targets), "bits": a.bits, "group": a.group,
                      "rewritten_shards": sorted(by_shard), "out": a.out.name}))


if __name__ == "__main__":
    main()
