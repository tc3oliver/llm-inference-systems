"""Attribute the decode:1 'other' and 'elementwise' kernels (AITER off and on, MTP off) to an owner.

Reads data/raw/profile/kernels-a{0,1}-mtp0.csv and chain-decode1-a0-mtp0.csv; writes data/raw/aiter-other/attribution.csv.
Owner labels come from the kernel name plus the source reads in aiter-other.md; nothing here is measured beyond the profile.
"""
import csv, re, sys, pathlib

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
prof = root / "data/raw/profile"
RULES = [  # (pattern, owner, covered_by)
    (r"dynamic_per_group_scaled_quant", "AITER per_1x128 activation quant (q1 + q2, 2 per MoE layer)", "moe-router.md"),
    (r"fillBufferUnAligned", "CK stage-1 split-K workspace memset", "moe-memset.md"),
    (r"sigmoid_kernel", "shared-expert gate sigmoid", "moe-glue.md"),
    (r"triton_poi_fused_mul_silu_slice", "shared-expert activation", "moe-glue.md"),
    (r"BinaryFunctor", "shared-expert output times gate", "moe-glue.md"),
    (r"topKPerRowDecode", "QSA indexer top-k (vLLM per_row, 1 per QSA layer)", "residual"),
    (r"FillFunctor<c10::BFloat16>", "QSA sparse output zero (qsa.py output.zero_(), 1 per QSA layer)", "residual"),
]
out = []
for tag in ("a0-mtp0", "a1-mtp0"):
    for r in csv.DictReader(open(prof / f"kernels-{tag}.csv")):
        if r["scenario"] != "decode:1" or r["op"] not in ("other", "elementwise"):
            continue
        owner, cov = "model-runner step glue (outside layers)", "residual"
        for pat, o, c in RULES:
            if re.search(pat, r["kernel"]):
                owner, cov = o, c
                break
        out.append((tag, r["op"], owner, cov, float(r["launches_per_step"]), float(r["total_us_per_step"]), r["kernel"][:120]))
with open(root / "data/raw/aiter-other/attribution.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "op", "owner", "covered_by", "launches_per_step", "us_per_step", "kernel"])
    for row in out:
        w.writerow(row[:4] + (f"{row[4]:.1f}", f"{row[5]:.2f}", row[6]))
from collections import defaultdict
agg = defaultdict(lambda: [0.0, 0.0])
for tag, op, owner, cov, n, us, _ in out:
    agg[(tag, cov, owner)][0] += n
    agg[(tag, cov, owner)][1] += us
for k, (n, us) in sorted(agg.items()):
    print(f"{k[0]} {k[1]:<14} {n:6.1f} {us:8.1f}  {k[2]}")
