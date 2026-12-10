"""Median MTP-off decode gap between two arms of data/mtp-multiprompt.jsonl, paired by (kind, j).

Usage: decode_gap_speed.py data/mtp-multiprompt.jsonl OUT.json FAST_MODEL SLOW_MODEL
Reports medians per arm, and the median per-prompt gap in tok/s and in ms per step, over all prompts and over the prompts
where both runs reached the full output length (a check that short outputs do not drive the gap).
"""
import json, statistics as st, sys

rows = [json.loads(l) for l in open(sys.argv[1])]
fast, slow = sys.argv[3:5]
off = {m: {(r["kind"], r["j"]): r for r in rows if r["model"] == m and r["setting"] == "off"} for m in (fast, slow)}
keys = sorted(set(off[fast]) & set(off[slow]))
assert len(keys) == len(off[fast]) == len(off[slow]), "arms do not cover the same prompts"
full = max(r["output_tokens"] for m in off for r in off[m].values())


def gap(ks):
    return {"prompts": len(ks),
            "median_tps_gap": round(st.median(off[fast][k]["decode_tps"] - off[slow][k]["decode_tps"] for k in ks), 3),
            "median_ms_per_step_gap": round(st.median(1000 / off[slow][k]["decode_tps"] - 1000 / off[fast][k]["decode_tps"] for k in ks), 3)}


out = {"fast": fast, "slow": slow, "pairing": "(kind, j)",
       "median_decode_tps": {m: round(st.median(r["decode_tps"] for r in off[m].values()), 3) for m in off},
       "all_prompts": gap(keys),
       "both_full_length": gap([k for k in keys if off[fast][k]["output_tokens"] == full == off[slow][k]["output_tokens"]])}
open(sys.argv[2], "w").write(json.dumps(out, indent=1) + "\n")
