"""agg_stack.py RUN_DIR OUT.csv -- combined-stack bench JSONs -> one CSV row per (mode, arm, concurrency, rep).

Prints per cell the round medians per arm, the ratio of round means against arm 1, and in how many rounds arm 3
beats arm 1. Reads only RUN_DIR/{mtp0,mtp3}/*.json written by stack_ab.sh (warm-up runs live in warm/ and are skipped).
"""

import csv
import glob
import json
import os
import re
import statistics
import sys

run, out = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(run, "mtp*", "*.json"))):
    m = re.fullmatch(r"(mtp\d)-a(\d)-c(\d+)-r(\d)\.json", os.path.basename(f))
    if not m:
        continue
    with open(f) as fh:
        d = json.load(fh)
    rows.append(
        {
            "mode": m[1],
            "arm": int(m[2]),
            "concurrency": int(m[3]),
            "rep": int(m[4]),
            "completed": d.get("completed"),
            "median_tpot_ms": d.get("median_tpot_ms"),
            "mean_tpot_ms": d.get("mean_tpot_ms"),
            "p99_tpot_ms": d.get("p99_tpot_ms"),
            "median_ttft_ms": d.get("median_ttft_ms"),
            "output_throughput": d.get("output_throughput"),
        }
    )
rows.sort(key=lambda r: (r["mode"], r["concurrency"], r["arm"], r["rep"]))
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} rows -> {out}")

cells = sorted({(r["mode"], r["concurrency"]) for r in rows})
for mode, c in cells:
    by = {}
    for r in rows:
        if r["mode"] == mode and r["concurrency"] == c:
            by.setdefault(r["arm"], {})[r["rep"]] = r
    print(f"{mode} c={c}")
    base = statistics.mean(x["median_tpot_ms"] for x in by[1].values())
    for arm in sorted(by):
        t = [by[arm][k]["median_tpot_ms"] for k in sorted(by[arm])]
        thr = statistics.mean(by[arm][k]["output_throughput"] for k in by[arm])
        print(f"  arm{arm} tpot={' / '.join(f'{x:.3f}' for x in t)} vs arm1 {statistics.mean(t) / base:.4f} tok/s={thr:.1f}")
    wins = sum(by[3][k]["median_tpot_ms"] < by[1][k]["median_tpot_ms"] for k in by[3] if k in by[1])
    print(f"  arm3 < arm1 in {wins}/{len(by[3])} rounds")
