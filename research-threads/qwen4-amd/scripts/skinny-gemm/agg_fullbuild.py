"""Aggregate e2e_fullbuild.sh results: one CSV row per (AITER, arm, concurrency, rep) from the vllm bench serve JSONs,
then per cell the mean of the per-rep median TPOT, its spread, and B/A.

Usage: python agg_fullbuild.py E2E_DIR OUT.csv
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

src, out = sys.argv[1], sys.argv[2]
rows = []
for p in sorted(glob.glob(os.path.join(src, "aiter*-*-r*-c*.json"))):
    m = re.match(r"aiter(\d)-([AB])-r(\d+)-c(\d+)\.json", os.path.basename(p))
    aiter, arm, rep, c = int(m[1]), m[2], int(m[3]), int(m[4])
    d = json.load(open(p))
    rows.append({"aiter": aiter, "arm": arm, "concurrency": c, "rep": rep, "bench_seed": rep,
                 "completed": d["completed"], "total_output_tokens": d["total_output_tokens"],
                 "median_tpot_ms": d["median_tpot_ms"], "mean_tpot_ms": d["mean_tpot_ms"],
                 "p99_tpot_ms": d["p99_tpot_ms"], "median_ttft_ms": d["median_ttft_ms"],
                 "median_itl_ms": d["median_itl_ms"], "output_throughput": d["output_throughput"],
                 "date": d.get("date")})
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} rows -> {out}")
for aiter in (1, 0):
    for c in (1, 8):
        cell = {a: [r["median_tpot_ms"] for r in rows if (r["aiter"], r["concurrency"], r["arm"]) == (aiter, c, a)]
                for a in "AB"}
        if not cell["A"] or not cell["B"]:
            continue
        ma, mb = statistics.mean(cell["A"]), statistics.mean(cell["B"])
        pairs = sum(b < a for a, b in zip(cell["A"], cell["B"]))
        print(f"aiter={aiter} c={c} A={[round(x, 3) for x in cell['A']]} B={[round(x, 3) for x in cell['B']]} "
              f"B/A={mb / ma:.4f} B lower in {pairs}/{len(cell['A'])} reps")
