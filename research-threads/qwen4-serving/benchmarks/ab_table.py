"""Matched A/B tables: median [min-max] over rounds, per step and arm, then effective concurrency and split gains.

  python ab_table.py 'results/raw/qual-*.jsonl'     (labels are <name>-<ARM>-r<round>; ARM is one letter)
1. per (step, arm): rounds, failed requests, swap-affected rounds, SLO attainment, aggregate output tok/s, goodput
   tok/s, peak footprint, hot cache used/cap, swap-in GB, per class TTFT p95 and TPOT p95 (each the per-round class
   percentile, then the median over rounds).
2. effective concurrency per arm: largest short-4k:c whose median SLO attainment is >= 0.95 with every smaller c passing.
3. gains between consecutive arms in order P N B F I (upstream version, settings, code): ratio of medians for aggregate
   tok/s, goodput and worst-class TTFT p95 / TPOT p95, marked "noise" when the arms' [min-max] ranges overlap.
"""
import glob, json, re, statistics as st, sys, collections
import swapinfo

swap = {}
cells = collections.defaultdict(list)
for fn in (f for f in glob.glob(sys.argv[1]) if not f.endswith(".checklist.jsonl")):
    swap.update(swapinfo.by_run(fn))
    for line in open(fn):
        r = json.loads(line)
        if r.get("record_type") != "summary":
            continue
        m = re.match(r".*-([A-Z])-r(\d+)/(.+)$", r["run_id"])
        if m:
            cells[(m[3], m[1])].append(r)


def vals(xs):
    return [x for x in xs if x is not None]


def rng(xs, d=3):
    xs = vals(xs)
    return "-" if not xs else f"{st.median(xs):.{d}g} [{min(xs):.{d}g}-{max(xs):.{d}g}]"


def worst(r, k):  # worst class percentile of one round
    v = vals(c[k]["p95"] for c in r["by_class"].values())
    return max(v) if v else None


print("step | arm | n | failed | swap-affected | SLO attain | agg tok/s | goodput tok/s | peak foot GB | hot cache used/cap GB | swap-in GB | per class: ttft p95 s | tpot p95 s")
for (step, arm), rs in sorted(cells.items()):
    cl = sorted({c for r in rs for c in r["by_class"]})
    per = "; ".join(f"{c}: {rng([r['by_class'][c]['ttft_s']['p95'] for r in rs if c in r['by_class']])} | "
                    f"{rng([r['by_class'][c]['tpot_s']['p95'] for r in rs if c in r['by_class']])}" for c in cl)
    print(f"{step} | {arm} | {len(rs)} | {sum(r['n_failed'] for r in rs)} | "
          f"{sum(swap.get(r['run_id'], {}).get('swap_affected', False) for r in rs)}/{len(rs)} | {rng([r['slo_attainment'] for r in rs])} | "
          f"{rng([r['aggregate_output_tok_s'] for r in rs])} | {rng([r['goodput_tok_s'] for r in rs])} | {rng([r['peak_footprint_gb'] for r in rs])} | "
          f"{rng([r.get('peak_hot_cache_gb') for r in rs])}/{rng([r.get('hot_cache_max_gb') for r in rs])} | {rng([r.get('swapin_gb') for r in rs])} | {per}")

arms = sorted({a for _, a in cells})
print("\neffective concurrency at SLO >= 0.95 (short-4k sweep, median attainment over rounds):")
for arm in arms:
    pts = sorted((int(s.split(":")[1]), st.median(vals(r["slo_attainment"] for r in rs)))
                 for (s, a), rs in cells.items() if a == arm and s.startswith("short-4k:") and vals(r["slo_attainment"] for r in rs))
    eff = 0
    for c, att in pts:
        if att >= 0.95:
            eff = c
        else:
            break
    print(f"  {arm}: {eff}  (levels {[(c, round(a, 2)) for c, a in pts]})")

order = [a for a in "PNBFI" if a in arms]
names = {("P", "N"): "upstream version", ("N", "B"): "settings", ("B", "I"): "code", ("N", "F"): "settings", ("B", "F"): "fix only", ("F", "I"): "code"}
metrics = [("agg tok/s", lambda r: r["aggregate_output_tok_s"], 1), ("goodput tok/s", lambda r: r["goodput_tok_s"], 1),
           ("TTFT p95 (worst class)", lambda r: worst(r, "ttft_s"), -1), ("TPOT p95 (worst class)", lambda r: worst(r, "tpot_s"), -1)]
print("\nsplit gains (ratio of medians, later/earlier; >1 is better for throughput, <1 is better for latency; noise = ranges overlap):")
for prev, cur in zip(order, order[1:]):
    print(f" {prev} -> {cur} ({names.get((prev, cur), '?')}):")
    for step in sorted({s for s, a in cells if a == cur} & {s for s, a in cells if a == prev}):
        out = []
        for name, f, sign in metrics:
            x, y = vals(f(r) for r in cells[(step, prev)]), vals(f(r) for r in cells[(step, cur)])
            if not x or not y or st.median(x) == 0:
                continue
            noise = max(min(x), min(y)) <= min(max(x), max(y))
            out.append(f"{name} {st.median(y) / st.median(x):.2f}{' noise' if noise else ''}")
        print(f"   {step}: " + "; ".join(out))

print("\ncorrectness checklist (passed/total per label; failing checks named):")
for fn in sorted(glob.glob(sys.argv[1].replace(".jsonl", ".checklist.jsonl"))):
    rows = [json.loads(l) for l in open(fn)]
    for k in range(0, len(rows)):
        if rows[k].get("summary"):
            bad = [x["check"] for x in rows[max(0, k - 11):k] if x.get("check") and not x["ok"]]
            print(f"  {fn.split('/')[-1][:-16]}: {rows[k]['passed']}/{rows[k]['total']}" + (f" FAILED {bad}" if bad else ""))
