"""Collect a prefix_hit_trace.sh PROBE session into rows (task #38).

usage: prefix_hit_probe_collect.py SESSION_DIR OUT_JSONL
Rows: kind=ttft (one per request, from prefix.jsonl; no text, only the completion hash flag) and
kind=step (one per HOSTPROBE line of a prefix-hit step, i.e. < 1000 scheduled tokens; the server
start's warm-up and first hit are flagged). Host times are perf_counter wall, no syncs."""
import glob
import json
import os
import sys

d, out = sys.argv[1], sys.argv[2]
rows = []
with open(os.path.join(d, "prefix.jsonl")) as fi:
    recs = [json.loads(line) for line in fi]
for r in recs:
    rows.append({"kind": "ttft", "arm": r["arm"], "round": r["round"], "rep": r["rep"], "which": r["which"],
                 "ttft_ms": r["ttft_s"] * 1e3 if r["ttft_s"] is not None else None,
                 "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"),
                 "same_text_as_cold": r.get("same_text_as_cold"), "warmup": r["rep"] == 0})
for f in sorted(glob.glob(os.path.join(d, "server-*.log"))):
    rd, arm = os.path.basename(f)[:-4].split("-")[1:3]
    with open(f, errors="replace") as fi:
        steps = [json.loads(line.split("HOSTPROBE ", 1)[1]) for line in fi if "HOSTPROBE " in line]
    hits = [s for s in steps if s["tokens"] < 1000]
    for i, s in enumerate(hits):
        rows.append({"kind": "step", "arm": arm, "round": int(rd), "index": i, "tokens": s["tokens"],
                     "warmup": i < 2, "execute_model_ms": s["execute_model_ms"], "step_ms": s["step_ms"],
                     "gpu_done_ms": s.get("gpu_done_ms"),
                     "gpu_span_ms": {k: v[1] for k, v in s.get("gpu_span_ms", {}).items()} or None,
                     "funcs_ms": {k: v[1] for k, v in s["funcs"].items()},
                     "funcs_calls": {k: v[0] for k, v in s["funcs"].items()}})
with open(out, "w") as fo:
    for r in rows:
        fo.write(json.dumps(r) + "\n")
print(out, len(rows))
