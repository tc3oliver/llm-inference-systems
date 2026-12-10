"""Summarise dflash_run.py speed records (dflash-plan.md): per model, arm and kind, paired against autoregressive on the same prompt.

    python dflash_summarize.py OUT.json speed-*.jsonl

Screening numbers: n is the number of distinct prompts; the interval is a 10,000-draw percentile bootstrap over prompts (seed 0) and
describes these prompts only. Tokens per step is output tokens over verify cycles of the per-sequence log line; null for autoregressive.
"""
import collections, json, math, random, sys

out, files = sys.argv[1], sys.argv[2:]
rows = [json.loads(line) for f in files for line in open(f)]
speed = [r for r in rows if "kind" in r]
peaks = {(r["model"], r["arm"], r["block"]): r["peak_rss_gb"] for r in rows if "peak_rss_gb" in r}
key = lambda r: (r["model"], r["block"], r["kind"], r["j"])
by = {a: {key(r): r for r in speed if r["arm"] == a} for a in ("ar", "d1", "d2", "d3")}
ar = by["ar"]


def boot(xs, rng=random.Random(0)):
    if len(xs) < 2:
        return None
    means = sorted(math.exp(sum(math.log(x) for x in rng.choices(xs, k=len(xs))) / len(xs)) for _ in range(10000))
    return [means[250], means[9750]]


groups = collections.defaultdict(list)
for r in speed:
    groups[(r["model"], r["arm"], "all")].append(r)
    groups[(r["model"], r["arm"], r["kind"])].append(r)
result = []
for (model, arm, kind), rs in sorted(groups.items()):
    ratios = [r["decode_tps"] / ar[key(r)]["decode_tps"] for r in rs if r["decode_tps"] and key(r) in ar and ar[key(r)]["decode_tps"]]
    cyc = [r for r in rs if r.get("cycles")]
    timing = [r["timing_ms"] for r in cyc if r.get("timing_ms")]
    vs = {}
    if arm == "dflash":
        for other in ("d1", "d2", "d3"):
            q = [r["decode_tps"] / by[other][key(r)]["decode_tps"] for r in rs if r["decode_tps"] and key(r) in by[other] and by[other][key(r)]["decode_tps"]]
            vs[f"ratio_vs_{other}_geomean"] = math.exp(sum(math.log(x) for x in q) / len(q)) if q else None
            vs[f"ratio_vs_{other}_ci95"] = boot(q)
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    result.append({
        "model": model, "arm": arm, "kind": kind, "n": len(rs),
        "decode_tps_mean": mean([r["decode_tps"] for r in rs if r["decode_tps"]]),
        "ttft_s_mean": mean([r["ttft_s"] for r in rs if r["ttft_s"]]),
        "ratio_vs_ar_geomean": math.exp(mean([math.log(x) for x in ratios])) if ratios else None,
        "ratio_vs_ar_ci95": boot(ratios) if arm != "ar" else None,
        "tokens_per_step": sum(r["mtp_tokens"] for r in cyc) / sum(r["cycles"] for r in cyc) if cyc else None,
        "accept_rate": sum(r["accepted"] for r in cyc) / sum(r["drafted"] for r in cyc) if cyc and sum(r["drafted"] for r in cyc) else None,
        "verify_ms_per_step": sum(t.get("backbone", 0) for t in timing) / sum(r["cycles"] for r in cyc) if timing else None,
        "draft_ms_per_step": sum(t.get("mtp", 0) for t in timing) / sum(r["cycles"] for r in cyc) if timing else None,
        **vs, "peak_rss_gb_max": max((v for (m, a, _), v in peaks.items() if m == model and a == arm and v is not None), default=None) if kind == "all" else None,
    })
json.dump(result, open(out, "w"), indent=1)
