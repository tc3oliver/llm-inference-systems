"""Cost table from an OMLX_STEP_TRACE file: seconds per phase, summing to the traced wall time.

  python trace_table.py trace.jsonl [...]
Wall time = last step end - first step start. A step's total is split into pre (async-remove drain,
memory checks), prefill (admission and chunk advances), decode (next_generated), post (response
processing, cleanup) and other (the remainder of the step); the gaps between working steps are idle.
"""
import json, sys

for fn in sys.argv[1:]:
    rows = [json.loads(l) for l in open(fn)]
    if not rows:
        print(fn, "no steps"); continue
    wall = rows[-1]["t"] + rows[-1]["total_s"] - rows[0]["t"]
    tot = {k: sum(r[f"{k}_s"] for r in rows) for k in ("pre", "prefill", "decode", "post")}
    steps = sum(r["total_s"] for r in rows)
    other = steps - sum(tot.values())
    idle = wall - steps
    print(f"{fn}: steps {len(rows)}, wall {wall:.1f}s")
    for k, v in {**tot, "other": other, "idle": idle}.items():
        print(f"  {k:8s} {v:8.1f}s {100 * v / wall:5.1f}%")
    stall = [r for r in rows if r["prefill_s"] > 0.5 and r["rows"] > 0]
    print(f"  steps with >0.5s prefill while {'>=1'} rows decoded: {len(stall)}; "
          f"their decode-row-seconds blocked: {sum(r['prefill_s'] * r['rows'] for r in stall):.0f}; "
          f"max prefill step {max(r['prefill_s'] for r in rows):.1f}s")
    cp = {}
    for r in rows:
        for k, v in r["copies"].items():
            c = cp.setdefault(k, [0, 0, 0.0]); c[0] += v["n"]; c[1] += v["bytes"]; c[2] += v["call_s"]
    for k, (n, b, s) in cp.items():
        print(f"  cache {k}: {n} calls, {b / 1e9:.1f} GB touched, {s:.2f}s in calls")
