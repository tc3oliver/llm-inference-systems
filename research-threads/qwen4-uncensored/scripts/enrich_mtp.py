"""Add the context-copy fields of the MTP log line to mtp-multiprompt.jsonl records.

    OMLX_RESEARCH_BASE=<base> python enrich_mtp.py IN.jsonl OUT.jsonl

The driver recorded accepted, drafted, cycles and tokens but not the line's `copy=<accepted>/<drafted> in <cycles>` field (a second, non-MTP draft
source). Requests were sequential, so the log lines inside the run's time window, minus the warm-ups, line up in order with the records of the
MTP-on settings. Records are matched in order on (tokens, cycles, accepted); the lines left over must equal the number of visits (one warm-up each), else abort. Numbers only are read from the log.
"""
import json, os, re, sys, time

rx = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d).*MTP\[\S+\] finish=(\S+) tokens=(\d+) cycles=(\d+) tok/cycle=[\d.]+ accept=(\d+)/(\d+).*?(?: copy=(\d+)/(\d+) in (\d+))? emits\[")
recs = [json.loads(l) for l in open(sys.argv[1])]
on = [r for r in recs if r["setting"] != "off"]
t0 = min(r["t"] for r in recs) - 90; t1 = max(r["t"] for r in recs) + 30
lines = []
for l in open(os.path.join(os.environ["OMLX_RESEARCH_BASE"], "logs", "server.log"), errors="replace"):
    m = rx.search(l)
    if m and t0 <= time.mktime(time.strptime(m[1], "%Y-%m-%d %H:%M:%S")) <= t1:  # log stamps are local time
        lines.append((int(m[3]), int(m[4]), int(m[5]), int(m[6]), int(m[7] or 0), int(m[8] or 0), int(m[9] or 0)))
i = 0; skipped = 0
for r in on:  # warm-ups are the lines that match no record; each visit has one
    while i < len(lines) and (lines[i][0], lines[i][1], lines[i][2]) != (r["mtp_tokens"], r["cycles"], r["accepted"]):
        i += 1; skipped += 1
    assert i < len(lines), ("no log line for record", r)
    r.update(copy_accepted=lines[i][4], copy_drafted=lines[i][5], copy_cycles=lines[i][6]); i += 1
skipped += len(lines) - i
visits = len({(r["model"], r["setting"], r["block"]) for r in on})
assert skipped == visits, (skipped, visits)
with open(sys.argv[2], "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in recs)
print(len(on), "records enriched and verified")
