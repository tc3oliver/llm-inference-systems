"""Compare the mtp.* tensors of several checkpoint directories byte for byte (names, dtypes, shapes, raw bytes); prints counts as JSON, exits nonzero on any difference.

    python compare_mtp.py DIR_A DIR_B [DIR_C ...]      the first directory is the reference
"""
import json, mmap, struct, sys
from pathlib import Path


def mtp(d):
    d = Path(d); idx = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]; out = {}
    for shard in sorted({f for k, f in idx.items() if k.startswith("mtp.")}):
        with open(d / shard, "rb") as fh:
            m = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ); n = struct.unpack("<Q", m[:8])[0]; h = json.loads(m[8:8 + n])
            for k, v in h.items():
                if k.startswith("mtp."):
                    a, b = v["data_offsets"]; out[k] = (v["dtype"], tuple(v["shape"]), bytes(m[8 + n + a:8 + n + b]))
    return out


ref = mtp(sys.argv[1]); res = {"tensors": len(ref), "compared": {}}; bad = 0
for d in sys.argv[2:]:
    o = mtp(d); same = sum(1 for k in ref if k in o and o[k] == ref[k]); res["compared"][Path(d).name] = {"identical": same, "extra_or_missing": len(set(ref) ^ set(o))}
    bad += (same != len(ref)) + len(set(ref) ^ set(o))
print(json.dumps(res)); sys.exit(1 if bad else 0)
