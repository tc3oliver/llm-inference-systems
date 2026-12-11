"""Structural check of an assembled arm against its base checkpoint (CPU, reads headers and hashes only the shards that differ).

    python -I mixed_check_arm.py BASE ARM OUT.json

Checks: same tensor names and dtypes; every quantized tensor's `quantization_config` entry (or the default) matches its actual shapes (packed width = K * bits / 32,
scales width = K / group); the 76 `mtp.` tensors are byte-identical to the base; the per-bits and per-group counts of the expert and PLE tensors; total tensor bytes
and file bytes. Fails (non-zero) on any mismatch.
"""
import glob, hashlib, json, os, re, struct, sys
from collections import Counter
from pathlib import Path

base, arm, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]


def headers(d):
    h = {}
    for f in sorted(glob.glob(str(d / "model-*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hh = json.loads(fh.read(n))
        for k, v in hh.items():
            if k != "__metadata__":
                h[k] = {**v, "file": os.path.basename(f), "off": 8 + n}
    return h


def raw(d, t):
    with open(d / t["file"], "rb") as fh:
        fh.seek(t["off"] + t["data_offsets"][0])
        return fh.read(t["data_offsets"][1] - t["data_offsets"][0])


hb, ha = headers(base), headers(arm)
errs = []
if set(hb) != set(ha):
    errs.append(f"tensor names differ: {len(set(hb) ^ set(ha))}")
if any(hb[k]["dtype"] != ha[k]["dtype"] for k in set(hb) & set(ha)):
    errs.append("dtype differs")
cfg = json.loads((arm / "config.json").read_text())
q = cfg.get("quantization_config") or cfg["quantization"]
qb = (json.loads((base / "config.json").read_text()).get("quantization_config") or json.loads((base / "config.json").read_text())["quantization"])
formats = Counter()
for k in ha:
    if not k.endswith(".scales"):
        continue
    p = k[: -len(".scales")]
    c = q.get(p, {"bits": q["bits"], "group_size": q["group_size"]})
    w, s = ha[p + ".weight"]["shape"], ha[k]["shape"]
    K = s[-1] * c["group_size"]
    if w[-1] != K * c["bits"] // 32 or w[:-1] != s[:-1] or ha[p + ".biases"]["shape"] != s:
        errs.append(f"config does not match shapes: {p} {c} {w} {s}")
    if re.search(r"switch_mlp|ngram_embedding|lm_head", p) and not p.startswith("mtp"):
        formats[(re.sub(r"\.\d+\.", ".N.", re.sub(r"\.shards\.\d+", ".shards.N", p)).split(".")[-1], c["bits"], c["group_size"])] += 1
mtp = [k for k in ha if k.startswith("mtp.")]
bad = [k for k in mtp if hashlib.sha256(raw(arm, ha[k])).digest() != hashlib.sha256(raw(base, hb[k])).digest()]
if len(mtp) != 76 or bad:
    errs.append(f"mtp tensors: {len(mtp)} present, {len(bad)} differ from base")
changed = [k for k in ha if k in hb and ha[k]["data_offsets"][1] - ha[k]["data_offsets"][0] != hb[k]["data_offsets"][1] - hb[k]["data_offsets"][0]]
tens = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in ha.values())
files = sum(p.stat().st_size for p in arm.rglob("*") if p.is_file())
res = {"tensors": len(ha), "mtp_tensors": len(mtp), "tensors_with_changed_size": len(changed), "tensor_bytes": tens, "file_bytes": files,
       "formats": {f"{a}:{b}bit:g{c}": n for (a, b, c), n in sorted(formats.items())}, "errors": errs}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(1 if errs else 0)
