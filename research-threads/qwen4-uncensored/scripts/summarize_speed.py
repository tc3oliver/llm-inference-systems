"""Per arm and cell medians over rounds from speed-*.jsonl.

    python summarize_speed.py DATA_DIR [OUT.json]

decode_tps and prefill tokens/s (prompt_tokens / prefill_s) as medians over the repeats present, with n; acceptance =
sum(accepted)/sum(drafted); tokens per cycle = sum(output_tokens)/sum(cycles) from the MTP log (the log's tok/cycle), accepted per cycle = sum(accepted)/sum(cycles); peak RSS maximum.
"""
import glob, json, pathlib, statistics as st, sys, collections

d = pathlib.Path(sys.argv[1]); out = collections.defaultdict(dict)
for f in sorted(d.glob("speed-*.jsonl")):
    arm = f.name[len("speed-Qwen4-35B-A3B-Uncensored-"):-6]
    cells = collections.defaultdict(list)
    for line in f.open():
        r = json.loads(line); cells[r["cell"]].append(r)
    for cell, rs in cells.items():
        m = [r["mtp"] for r in rs if r.get("mtp") and r["mtp"].get("cycles")]
        acc = sum(x["accepted"] for x in m); dr = sum(x["drafted"] for x in m); cy = sum(x["cycles"] for x in m)
        toks = sum(r["output_tokens"] for r in rs if r.get("mtp") and r["mtp"].get("cycles"))
        out[arm][cell] = {"n": len(rs), "decode_tps_median": st.median(r["decode_tps"] for r in rs),
                          "decode_tps_all": [round(r["decode_tps"], 1) for r in rs],
                          "prefill_tps_median": st.median(r["prompt_tokens"] / r["prefill_s"] for r in rs if r.get("prefill_s")),
                          "prompt_tokens": rs[0]["prompt_tokens"], "accept_rate": acc / dr if dr else None,
                          "tokens_per_step": toks / cy if cy else None, "accepted_per_cycle": acc / cy if cy else None, "peak_rss_gb_max": max(r["peak_rss_gb"] for r in rs if r["peak_rss_gb"])}
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
for arm, cs in out.items():
    print(arm)
    for c, v in cs.items():
        print(f"  {c:16s} n={v['n']} dec {v['decode_tps_median']:6.1f} pre {v['prefill_tps_median']:7.0f} acc {v['accept_rate'] if v['accept_rate'] is None else round(v['accept_rate'],3)} tok/cycle {v['tokens_per_step'] and round(v['tokens_per_step'],2)} acc/cycle {v['accepted_per_cycle'] and round(v['accepted_per_cycle'],2)}")
