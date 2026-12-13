"""Owner-list tables for the final P/N/B/I comparison, pooled over rounds from results/raw/<name>-<ARM>-r<k>.jsonl.
   python benchmarks/final_report.py [name=qual]   (decode tok/s = server-reported decode rate; cache hit = sum cached / sum prompt tokens)"""
import glob, json, re, statistics as st, sys, collections
name = sys.argv[1] if len(sys.argv) > 1 else "qual"
R = collections.defaultdict(list); S = collections.defaultdict(list)
for fn in glob.glob(f"results/raw/{name}-[PNBI]-r*.jsonl"):
    for l in open(fn):
        r = json.loads(l); t = r.get("record_type")
        if t not in ("request", "summary"): continue
        m = re.match(rf"{name}-([PNBI])-r\d+/(.+)$", r["run_id"])
        (R if t == "request" else S)[(m[2], m[1])].append(r)
def q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return None if not xs else xs[min(len(xs) - 1, int(p * len(xs)))]
med = lambda xs: (lambda v: st.median(v) if v else None)([x for x in xs if x is not None])
f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
steps = ["short-4k:1", "short-4k:2", "short-4k:4", "short-4k:8", "api-1k:4", "agent-tools", "sustained-mixed", "ctx-32k:4", "mix-128k+3x8k"]
print("step | arm | decode tok/s p50 | agg tok/s | goodput | SLO | TTFT p50/p95 s | TPOT p50/p95 s | cache hit | peak foot GB")
for s in steps:
    for a in "PNBI":
        rq = [r for r in R[(s, a)] if r["status"] == "ok"]; sm = S[(s, a)]
        c = sum(r["cached_tokens"] or 0 for r in rq); p = sum(r["prompt_tokens"] or 0 for r in rq)
        print(f"{s} | {a} | {f(med([r['server_decode_tps'] for r in rq]),1)} | {f(med([x['aggregate_output_tok_s'] for x in sm]),1)} | "
              f"{f(med([x['goodput_tok_s'] for x in sm]),1)} | {f(med([x['slo_attainment'] for x in sm]))} | "
              f"{f(q([r['ttft_s'] for r in rq],.5),1)}/{f(q([r['ttft_s'] for r in rq],.95),1)} | "
              f"{f(q([r['tpot_s'] for r in rq],.5),4)}/{f(q([r['tpot_s'] for r in rq],.95),4)} | {f(c/p if p else None)} | {f(med([x['peak_footprint_gb'] for x in sm]),1)}")
print("\nprefix cache hit by class (cached/prompt tokens)")
for s in steps:
    for a in "PNBI":
        by = collections.defaultdict(lambda: [0, 0])
        for r in R[(s, a)]:
            if r["status"] == "ok": by[r["cls"]][0] += r["cached_tokens"] or 0; by[r["cls"]][1] += r["prompt_tokens"] or 0
        print(f"{s} | {a} | " + ", ".join(f"{k} {v[0]/v[1]:.2f}" for k, v in sorted(by.items()) if v[1]))
print("\ngains, ratio of per-arm medians (agg tok/s, goodput, TTFT p95, TPOT p95); P->I overall")
for s in steps:
    v = {a: (med([x["aggregate_output_tok_s"] for x in S[(s, a)]]), med([x["goodput_tok_s"] for x in S[(s, a)]]),
             q([r["ttft_s"] for r in R[(s, a)] if r["status"] == "ok"], .95), q([r["tpot_s"] for r in R[(s, a)] if r["status"] == "ok"], .95)) for a in "PNBI"}
    g = lambda x, y: " ".join(f(None if (x[i] is None or y[i] in (None, 0)) else x[i] / y[i]) for i in range(4))
    print(f"{s} | P->N {g(v['N'],v['P'])} | N->B {g(v['B'],v['N'])} | B->I {g(v['I'],v['B'])} | P->I {g(v['I'],v['P'])}")
