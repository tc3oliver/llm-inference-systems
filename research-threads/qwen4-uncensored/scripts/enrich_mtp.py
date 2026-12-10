"""Add the context-copy fields of the MTP log line to mtp-multiprompt.jsonl records.

    OMLX_RESEARCH_BASE=<base> python enrich_mtp.py IN.jsonl OUT.jsonl

The driver recorded accepted, drafted, cycles and tokens but not the line's `copy=<accepted>/<drafted> in <cycles>` field (a second, non-MTP draft
source). Requests were sequential, so the log lines in the run's time window, minus the 16-token warm-ups, line up in order with the records of the
MTP-on settings. Every pair is checked on tokens and cycles; any mismatch aborts. Numbers only are read from the log.
"""
import json, os, re, sys

rx = re.compile(r"MTP\[\S+\] finish=\S+ tokens=(\d+) cycles=(\d+) tok/cycle=[\d.]+ accept=(\d+)/(\d+).*?(?: copy=(\d+)/(\d+) in (\d+))? emits\[")
recs = [json.loads(l) for l in open(sys.argv[1])]
on = [r for r in recs if r["setting"] != "off"]
t0 = min(r["t"] for r in recs) - 600
lines = []
for l in open(os.path.join(os.environ["OMLX_RESEARCH_BASE"], "logs", "server.log"), errors="replace"):
    m = rx.search(l)
    if m and int(m[1]) > 16:
        lines.append((int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5] or 0), int(m[6] or 0), int(m[7] or 0)))
# the server log also holds earlier runs; take the suffix whose length matches the records
lines = lines[len(lines) - len(on):]
assert len(lines) == len(on), (len(lines), len(on))
for r, (tok, cyc, acc, dr, ca, cd, cc) in zip(on, lines):
    assert r["mtp_tokens"] == tok and r["cycles"] == cyc and r["accepted"] == acc, (r, tok, cyc, acc)
    r.update(copy_accepted=ca, copy_drafted=cd, copy_cycles=cc)
with open(sys.argv[2], "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in recs)
print(len(on), "records enriched and verified")
