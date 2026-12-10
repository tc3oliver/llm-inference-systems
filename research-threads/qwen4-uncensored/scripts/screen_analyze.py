"""Summaries of the stage-1 screening data (RUNPLAN.md, reduced plan). Numbers only; every ratio is paired by prompt.

    python screen_analyze.py kinds|identity|context|concurrency RECORDS.jsonl OUT.json

kinds: per arm and kind, the geometric-mean ratio of decode tok/s at each depth to autoregressive on the same prompts, 95% percentile bootstrap over
prompts (10,000 draws, seed 0), plus mean acceptance (accepted/drafted) per depth; a prompt counts for an arm only if every setting reached 256 tokens.
identity: per arm and label, counts of classes (identical, diverges, different_length, no_logprobs, error), near-ties, and the list of (match_len, gap).
context, concurrency: medians per cell with the number of requests and the admission outcomes (HTTP status of refused requests).
"""
import collections, json, statistics, sys
import numpy as np

mode, src, dst = sys.argv[1:4]
rows = [json.loads(l) for l in open(src)]
rng = np.random.default_rng(0)


def boot(x, geo=True):
    x = np.array(x); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(axis=1); f = np.exp if geo else (lambda v: v)
    return {"n": len(x), "estimate": float(f(x.mean())), "ci_low": float(f(np.percentile(b, 2.5))), "ci_high": float(f(np.percentile(b, 97.5)))}


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


out = {}
if mode == "kinds":
    D = collections.defaultdict(dict)
    for r in rows: D[(r["model"], r["setting"])][(r["kind"], r["j"])] = r
    for arm in sorted({k[0] for k in D}):
        sets = [s for (m, s) in D if m == arm]
        ok = [p for p in set.intersection(*[set(D[(arm, s)]) for s in sets])
              if all(D[(arm, s)][p].get("output_tokens") == 256 and D[(arm, s)][p].get("decode_tps") for s in sets)]
        out[arm] = {"valid_prompts": len(ok), "total_prompts": len(set.union(*[set(D[(arm, s)]) for s in sets])), "by_kind": {}}
        for kind in sorted({p[0] for p in ok} | {"all"}):
            ps = [p for p in ok if kind == "all" or p[0] == kind]
            e = {"n": len(ps), "ar_decode_tps_median": med([D[(arm, "ar")][p]["decode_tps"] for p in ps]) if "ar" in sets else None}
            for s in sets:
                if s == "ar": continue
                e[s] = {"ratio_to_ar": boot([np.log(D[(arm, s)][p]["decode_tps"] / D[(arm, "ar")][p]["decode_tps"]) for p in ps]) if ps else None,
                        "acceptance_mean": (lambda a: float(np.mean(a)) if a else None)(
                            [D[(arm, s)][p]["accepted"] / D[(arm, s)][p]["drafted"] for p in ps if D[(arm, s)][p].get("drafted")])}
            out[arm]["by_kind"][kind] = e
elif mode == "identity":
    for r in rows:
        e = out.setdefault(r["model"], {}).setdefault(r["label"], {"classes": collections.Counter(), "near_ties": 0, "divergences": []})
        e["classes"][r.get("class") or "reference"] += 1
        if r.get("class") == "diverges":
            e["near_ties"] += bool(r.get("near_tie")); e["divergences"].append({"kind": r["kind"], "match_len": r["match_len"], "ref_gap_nats": r.get("ref_gap_nats")})
    for a in out.values():
        for e in a.values(): e["classes"] = dict(e["classes"])
elif mode == "context":
    g = collections.defaultdict(list)
    for r in rows: g[(r["model"], r["setting"], r["context"])].append(r)
    for (m, s, c), v in sorted(g.items()):
        good = [x for x in v if not x.get("error")]
        out.setdefault(m, {}).setdefault(s, {})[str(c)] = {
            "requests": len(v), "refused": [x["error"] for x in v if x.get("error")], "prompt_tokens": med([x.get("prompt_tokens") for x in good]),
            "ttft_s": med([x.get("ttft_s") for x in good]), "prefill_s": med([x.get("prefill_s") for x in good]), "decode_tps": med([x.get("decode_tps") for x in good]),
            "footprint_peak_gb_max": max([x["footprint_peak_gb"] for x in v if x.get("footprint_peak_gb") is not None], default=None)}
else:
    g = collections.defaultdict(list)
    for r in rows: g[(r["model"], r["setting"], r["context"], r["concurrency"])].append(r)
    for (m, s, c, n), v in sorted(g.items()):
        reqs = [q for x in v for q in x["requests"] if not q.get("error")]
        out.setdefault(m, {}).setdefault(s, {}).setdefault(str(c), {})[str(n)] = {
            "batches": len(v), "failed_requests": sum(1 for x in v for q in x["requests"] if q.get("error")), "per_request_decode_tps_median": med([q.get("decode_tps") for q in reqs]),
            "ttft_s_median": med([q.get("ttft_s") for q in reqs]), "total_tps_median": med([x["total_tps"] for x in v]),
            "footprint_peak_gb_max": max([x["footprint_peak_gb"] for x in v if x.get("footprint_peak_gb") is not None], default=None)}
json.dump(out, open(dst, "w"), indent=1)
print(json.dumps(out, indent=1)[:3000])
