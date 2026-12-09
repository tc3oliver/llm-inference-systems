"""Per-call kernel breakdown from mb_moe.py --prof runs under rocprofv3.
usage: mb36_prof.py PROF_ROOT PROF_JSONL  -> one JSON row per (dir, M) on stdout.
Segments: one --selected-regions region per M (gaps > 20 ms split them), in the order of the M list."""
import csv, glob, json, os, sys, collections
root, meta = sys.argv[1], sys.argv[2]
info = collections.defaultdict(list)
for l in open(meta):
    r = json.loads(l); info[r["tag"]].append(r)
for d in sorted(glob.glob(f"{root}/*/")):
    tag = os.path.basename(d.rstrip("/"))
    f = glob.glob(f"{d}/**/k_kernel_trace.csv", recursive=True)
    if not f or tag not in info: continue
    rows = sorted(csv.DictReader(open(f[0])), key=lambda r: int(r["Start_Timestamp"]))
    seg = [[rows[0]]]
    for a, b in zip(rows, rows[1:]):
        if int(b["Start_Timestamp"]) - int(a["End_Timestamp"]) > 20_000_000: seg.append([])
        seg[-1].append(b)
    runs = info[tag]; seg = seg[-len(runs):]
    for r, s in zip(runs, seg):
        ncalls = r["calls"] * r["iters"]
        moe = [x for x in s if x["Kernel_Name"].startswith("fused_moe_kernel")]
        # w1 launch precedes w2 within a call; split by order
        w1 = [(int(x["End_Timestamp"]) - int(x["Start_Timestamp"])) / 1000 for x in moe[0::2]]
        w2 = [(int(x["End_Timestamp"]) - int(x["Start_Timestamp"])) / 1000 for x in moe[1::2]]
        tot = sum((int(x["End_Timestamp"]) - int(x["Start_Timestamp"])) / 1000 for x in s)
        span = (int(s[-1]["End_Timestamp"]) - int(s[0]["Start_Timestamp"])) / 1000
        other = collections.Counter()
        for x in s:
            if not x["Kernel_Name"].startswith("fused_moe_kernel"):
                other[x["Kernel_Name"][:40]] += (int(x["End_Timestamp"]) - int(x["Start_Timestamp"])) / 1000 / ncalls
        print(json.dumps({"tag": tag, "M": r["M"], "calls": ncalls, "moe_launches": len(moe),
                          "w1_us": sum(w1) / len(w1), "w2_us": sum(w2) / len(w2),
                          "w1_grid": moe[0]["Grid_Size_X"], "w2_grid": moe[1]["Grid_Size_X"],
                          "kernel_sum_us_per_call": tot / ncalls, "span_us_per_call": span / ncalls,
                          "other_us_per_call": {k: round(v, 2) for k, v in other.most_common(6)}}))
