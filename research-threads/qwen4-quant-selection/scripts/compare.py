"""Side-by-side step summaries of serving runs: compare.py <results dir> <label> <label> ..."""
import json, sys
d, labels = sys.argv[1], sys.argv[2:]
rows = {}
for l in labels:
    for line in open(f"{d}/qs-{l}.jsonl"):
        r = json.loads(line)
        if r.get("record_type") != "summary": continue
        cls = r.get("by_class") or {}
        ttft = max((c.get("ttft_s", {}).get("p95") or 0) for c in cls.values()) if cls else None
        m = r.get("mtp_log") or {}
        rows.setdefault(r["run_id"].split("/", 1)[1], {})[l] = (
            r.get("n_failed"), r.get("slo_attainment"), r.get("aggregate_output_tok_s"), r.get("goodput_tok_s"), ttft,
            r.get("peak_footprint_gb"), m.get("accept_rate"))
print("step | " + " | ".join(labels) + "   (fail, slo, agg tok/s, goodput tok/s, worst-class ttft p95 s, peak GB, mtp accept)")
f = lambda x: "-" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))
for step, by in rows.items():
    print(step, "|", " | ".join(" ".join(f(v) for v in by[l]) if l in by else "-" for l in labels))
