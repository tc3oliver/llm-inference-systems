"""Table of summary records from results/raw/*.jsonl; effective concurrency per sweep.

  python summarize.py results/raw/baseline-*.jsonl [--attain 0.95]
Effective concurrency = largest swept concurrency whose SLO attainment >= --attain and
whose every smaller level also met it (a sweep that dips and recovers stops at the dip).
"""
import argparse, json, collections
import swapinfo

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--attain", type=float, default=0.95)
a = ap.parse_args()
f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
sweeps = collections.defaultdict(list)
print("label/step | n fail | slo | agg tok/s | good tok/s | ttft p50/p95 | tpot p50/p95 (all classes) | foot GB | swap GB | mtp acc | swap d GB (affected)")
for fn in a.files:
    sw = swapinfo.by_run(fn)
    for line in open(fn):
        r = json.loads(line)
        if r["record_type"] != "summary":
            continue
        cl = r["by_class"].values()
        # pooled percentiles are not recomputable from class percentiles; show worst class p95 and first p50
        p50 = max((c["ttft_s"]["p50"] or 0) for c in cl); p95 = max((c["ttft_s"]["p95"] or 0) for c in cl)
        t50 = max((c["tpot_s"]["p50"] or 0) for c in cl); t95 = max((c["tpot_s"]["p95"] or 0) for c in cl)
        print(f"{r['run_id']} | {r['n_requests']} {r['n_failed']} | {f(r['slo_attainment'])} | {f(r['aggregate_output_tok_s'],1)} | "
              f"{f(r['goodput_tok_s'],1)} | {f(p50)}/{f(p95)} | {f(t50,3)}/{f(t95,3)} | {f(r['peak_footprint_gb'],1)} | "
              f"{f(r['peak_swap_used_gb'],1)} | {f(r['mtp_log']['accept_rate'],3)} | "
              f"{f(sw.get(r['run_id'],{}).get('swap_used_delta_gb'))} ({'yes' if sw.get(r['run_id'],{}).get('swap_affected') else 'no'})")
        if r["concurrency_arg"]:
            sweeps[(fn, r["scenario"])].append((r["concurrency_arg"], r["slo_attainment"]))
for (fn, sc), pts in sweeps.items():
    eff = 0
    for c, att in sorted(pts):
        if att is not None and att >= a.attain:
            eff = c
        else:
            break
    print(f"effective concurrency @SLO>={a.attain}: {sc} = {eff} (levels {sorted(pts)})")
