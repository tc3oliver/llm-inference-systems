# dwq-diagnosis.md a1: how far did the float32 masters move from the control after N steps, against bf16 spacing?
#   dwq_bf16_spacing.py CKPT CONTROL_DIR OUT.jsonl     (numpy only; reads one tensor at a time)
import json, struct, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dwq_io

ckpt, control, out = sys.argv[1], sys.argv[2], sys.argv[3]
head, base = dwq_io.read_header(ckpt)
step = int(head["__metadata__"]["step"])
rows = []
with open(ckpt, "rb") as f:
    for k in sorted(k for k in head if k.startswith("p/")):
        e = head[k]; lo, hi = e["data_offsets"]
        f.seek(base + lo); m = dwq_io.from_bytes(f.read(hi - lo), "F32", e["shape"]).ravel()
        c = dwq_io.read_tensor(control, dwq_io.PREFIX + k[2:]).ravel()          # bf16 value as float32
        a = np.abs(c); nz = a > 0
        ulp = np.where(nz, 2.0 ** (np.floor(np.log2(np.where(nz, a, 1.0))) - 7), 0.0)
        d = np.abs(m - c)
        mb = dwq_io.from_bytes(dwq_io.to_bytes(m, "BF16"), "BF16", m.shape)
        rows.append({"tensor": k[2:], "step": step, "n": int(m.size),
                     "median_abs_control": float(np.median(a)), "median_ulp": float(np.median(ulp[nz])),
                     "median_abs_move": float(np.median(d)), "p99_abs_move": float(np.percentile(d, 99)),
                     "median_rel_move": float(np.median(d[nz] / a[nz])),
                     "share_move_below_half_ulp": float(np.mean(d[nz] < ulp[nz] / 2)),
                     "share_bf16_changed": float(np.mean(mb != c))})
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
for kind in ("scales", "biases"):
    s = [r for r in rows if r["tensor"].endswith(kind)]
    med = lambda key: float(np.median([r[key] for r in s]))
    print(kind, len(s), {k: round(med(k), 7) for k in ("median_abs_control", "median_ulp", "median_abs_move", "median_rel_move", "share_move_below_half_ulp", "share_bf16_changed")})
