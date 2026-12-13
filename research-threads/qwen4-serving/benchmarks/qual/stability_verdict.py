"""Grade a stability run against the lead's criteria.

  python stability_verdict.py results/raw/<label>.jsonl [--min-hours 1.0]
Pass = no abort record, 0 failed requests, footprint slope over the last 60 min of samples < 0.5 GB/h, median swap-in
rate over the run < 20 MB/s (difference of the cumulative counters between consecutive 30 s samples).
Exit 0 pass, 1 fail, 2 the run is shorter than --min-hours (slope not judged) and no other check failed.
"""
import argparse, json, statistics as st, sys

ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--min-hours", type=float, default=1.0)
a = ap.parse_args()
reqs, samples, aborts = [], [], []
for line in open(a.file):
    r = json.loads(line)
    {"request": reqs, "sample": samples, "abort": aborts}.get(r["record_type"], []).append(r)
failed = sum(r["status"] != "ok" for r in reqs)
fp = [(s["t_s"], s["footprint_gb"]) for s in samples if s.get("footprint_gb") is not None]
slope, span_h = None, ((fp[-1][0] - fp[0][0]) / 3600 if fp else 0)
tail = [p for p in fp if fp and p[0] >= fp[-1][0] - 3600]
if len(tail) > 2:  # least-squares slope, GB per hour
    xs = [p[0] / 3600 for p in tail]; ys = [p[1] for p in tail]; mx, my = st.mean(xs), st.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
rates = [(q["swapins_gb"] - p["swapins_gb"]) * 1024 / (q["t_s"] - p["t_s"]) for p, q in zip(samples, samples[1:])
         if p.get("swapins_gb") is not None and q.get("swapins_gb") is not None and q["t_s"] > p["t_s"]]
med = st.median(rates) if rates else None
checks = {"no_abort": not aborts, "no_failed_requests": failed == 0,
          "footprint_slope_lt_0.5GB_per_h": slope is not None and slope < 0.5,
          "median_swapin_lt_20MBs": med is not None and med < 20}
short = span_h < a.min_hours
print(json.dumps({"requests": len(reqs), "failed": failed, "aborts": [x["reason"] for x in aborts], "span_h": round(span_h, 2),
                  "footprint_slope_gb_per_h": slope, "median_swapin_mb_s": med, "checks": checks,
                  "too_short_for_slope": short, "pass": all(checks.values()) and not short}))
others = [v for k, v in checks.items() if "slope" not in k]
sys.exit(1 if not all(others) else 2 if short else 0 if all(checks.values()) else 1)
