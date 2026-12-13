"""Grade qsa_quality.py output: NIAH accuracy per arm; per trace, first divergence index vs the reference arm,
and over the shared-context positions the mean top-k KL(ref||arm) (renormalized over the shared top-k) and
top-1 agreement. usage: qsa_quality_grade.py REF_LABEL file.jsonl [file2.jsonl ...]"""
import json, math, sys, collections

ref = sys.argv[1]; rows = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
by = collections.defaultdict(list)
for r in rows: by[(r["label"], r["kind"])].append(r)
for (lab, kind), rs in sorted(by.items()):
    if kind == "niah":
        print(f"{lab} niah {sum(r['ok'] for r in rs)}/{len(rs)}")
refs = {r["i"]: r for r in by.get((ref, "trace"), [])}
for (lab, kind), rs in sorted(by.items()):
    if kind != "trace" or lab == ref: continue
    div, kls, agree, n = [], [], 0, 0
    for r in rs:
        base = refs.get(r["i"])
        if not base: continue
        d = next((k for k, (x, y) in enumerate(zip(base["pos"], r["pos"])) if x["tok"] != y["tok"]), min(len(base["pos"]), len(r["pos"])))
        div.append(d)
        for x, y in zip(base["pos"][:d + 1], r["pos"][:d + 1]):   # position d shares context too (same history)
            n += 1; agree += x["tok"] == y["tok"]
            p, q = dict(x["top"]), dict(y["top"]); ks = [k for k in p if k in q]
            if len(ks) < 3: continue
            ps = [math.exp(p[k]) for k in ks]; qs = [math.exp(q[k]) for k in ks]; sp, sq = sum(ps), sum(qs)
            kls.append(sum(a / sp * math.log((a / sp) / (b / sq)) for a, b in zip(ps, qs)))
    print(f"{lab} vs {ref}: first-divergence idx {div}; shared positions {n}; top1 agree {agree/n:.4f}; "
          f"mean topk KL {sum(kls)/max(len(kls),1):.5f} over {len(kls)} positions")
