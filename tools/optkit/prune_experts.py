"""Build a pruned checkpoint from a prune plan (`expert_saliency.py plan`).

Reads safetensors headers and tensor bytes only, no ML runtime: for each main-model layer
the plan drops experts from every tensor with a leading expert axis under `mlp.switch_mlp.`
and from `mlp.gate.weight` (router rows), keeping the surviving experts in their original
order so router row i is still expert i. Non-tensor files are symlinked and `num_experts`
in `text_config` is set to the kept count. The MTP head (`mtp.*`) is copied unpruned: no
saliency was scored for it, so a pruned checkpoint cannot serve its MTP head.
`oqh_signs` tensors are Hadamard signs over the input features, not expert-indexed, and are
copied as they are.
"""

import argparse
import json
import mmap
import os
import re
import struct
from pathlib import Path

_EXPERT = re.compile(r"^(?:model\.language_model|language_model\.model)\.layers\.(\d+)\.mlp\.(?:switch_mlp\.|gate\.weight$)")


def _is_expert_tensor(name):
    return None if name.endswith("oqh_signs") else _EXPERT.match(name)


def prune(src, dst, plan):
    src, dst = Path(src), Path(dst)
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} exists and is not empty")
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(src / "config.json"))
    e = cfg["text_config"].get("num_experts")
    if not e:
        raise SystemExit(f"{src.name} has no routed experts (model_type {cfg['model_type']!r}): nothing to prune")
    prune_l = plan["prune"]
    kept_n = e - len(prune_l[0])
    if any(len(p) != len(prune_l[0]) or len(set(p)) != len(p) or max(p, default=0) >= e for p in prune_l):
        raise SystemExit("plan: lists must have equal length, no duplicates, indices below num_experts")
    total = 0
    for sf in sorted(src.glob("*.safetensors")):
        with open(sf, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            base = 8 + n
            meta = hdr.pop("__metadata__", None)
            out, chunks, off = {}, [], 0
            for name in sorted(hdr, key=lambda k: hdr[k]["data_offsets"][0]):
                h = hdr[name]
                a, b = h["data_offsets"]
                raw = mm[base + a : base + b]
                shape = list(h["shape"])
                m = _is_expert_tensor(name)
                if m:
                    li = int(m.group(1))
                    if shape[0] != e or li >= len(prune_l):
                        raise SystemExit(f"{name}: leading axis {shape[0]} is not {e} experts")
                    keep = sorted(set(range(e)) - set(prune_l[li]))
                    row = (b - a) // e
                    raw = b"".join(raw[i * row : (i + 1) * row] for i in keep)
                    shape[0] = kept_n
                out[name] = {"dtype": h["dtype"], "shape": shape, "data_offsets": [off, off + len(raw)]}
                chunks.append(raw)
                off += len(raw)
            mm.close()
        total += off
        head = ({"__metadata__": meta} if meta else {}) | out
        hb = json.dumps(head, separators=(",", ":")).encode()
        hb += b" " * (-len(hb) % 8)
        with open(dst / sf.name, "wb") as w:
            w.write(struct.pack("<Q", len(hb)) + hb)
            for c in chunks:
                w.write(c)
    for f in src.iterdir():
        if f.suffix != ".safetensors" and f.name not in ("config.json", "model.safetensors.index.json"):
            os.symlink(f.resolve(), dst / f.name)
    idx = json.load(open(src / "model.safetensors.index.json"))
    idx["metadata"] = {**idx.get("metadata", {}), "total_size": total}
    json.dump(idx, open(dst / "model.safetensors.index.json", "w"))
    cfg["text_config"]["num_experts"] = kept_n
    json.dump(cfg, open(dst / "config.json", "w"), indent=2)
    return kept_n, total


def main():
    p = argparse.ArgumentParser(prog="prune_experts")
    p.add_argument("--src", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    k, t = prune(a.src, a.out, json.load(open(a.plan)))
    print(f"kept {k} experts per layer, {t / 1e9:.3f} GB of tensors")


if __name__ == "__main__":
    main()
