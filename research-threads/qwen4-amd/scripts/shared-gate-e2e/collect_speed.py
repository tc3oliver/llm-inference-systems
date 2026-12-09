"""collect_speed.py SPEED_DIR OUT_JSONL -- task #55: one row per timed bench cell of ab_gate.sh (no text), plus, per
server start, the path-probe counts (last SGPROBE line per process) and for MTP3 the server's summed spec-decode
acceptance (all 10 s intervals of that start: warmups and both concurrencies)."""
import glob
import json
import os
import re
import sys

d, outp = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(d, "sg-*-c*-r*.json"))):
    m = re.search(r"sg-([\w-]+?)-(stock|patched)-c(\d+)-r(\d)\.json$", f)
    setting, arm, c, r = m.groups()
    with open(f) as fh:
        j = json.load(fh)
    rows.append({"kind": "bench", "setting": setting, "arm": arm, "conc": int(c), "round": int(r),
                 "completed": j["completed"], "num_prompts": j.get("num_prompts"),
                 "median_tpot_ms": j["median_tpot_ms"], "p90_tpot_ms": j.get("p90_tpot_ms"),
                 "median_ttft_ms": j["median_ttft_ms"], "output_throughput": j.get("output_throughput")})
ansi = re.compile(r"\x1b\[[0-9;]*m")
for f in sorted(glob.glob(os.path.join(d, "sg-*.server-*-r*.log"))):
    m = re.search(r"sg-([\w-]+?)\.server-(stock|patched)-r(\d)\.log$", f)
    setting, arm, r = m.groups()
    probe, acc, dra, posts = {}, 0, 0, 0
    with open(f, errors="replace") as fh:
        for line in fh:
            line = ansi.sub("", line)
            if "SGPROBE " in line:
                p = json.loads(line.split("SGPROBE ", 1)[1])
                probe[p["pid"]] = {k: p[k] for k in ("mlp_gate_calls", "fused_kernel", "fused_fallback")}
            elif "SpecDecoding metrics" in line:
                acc += int(re.search(r"Accepted: (\d+) tokens", line).group(1))
                dra += int(re.search(r"Drafted: (\d+) tokens", line).group(1))
            elif 'method=POST uri="/v1/completions"' in line:
                posts += 1
    tot = {k: sum(v[k] for v in probe.values()) for k in ("mlp_gate_calls", "fused_kernel", "fused_fallback")}
    rows.append({"kind": "server", "setting": setting, "arm": arm, "round": int(r), "completion_posts": posts,
                 "probe": tot or None,
                 "mean_acceptance_length": (1 + 3 * acc / dra) if dra else None})
with open(outp, "w") as fh:
    fh.writelines(json.dumps(r) + "\n" for r in rows)
print(outp, len(rows))
