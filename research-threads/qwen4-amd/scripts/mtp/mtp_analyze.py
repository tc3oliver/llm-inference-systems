#!/usr/bin/env python3
"""usage: mtp_analyze.py TAGPREFIX... ; per-server/pass acceptance, and output-hash agreement across passes, servers and arms."""
import os, sys, json, glob, collections, statistics as st
B = os.environ["WORK"] + "/mtp"
rows = {}
for f in sorted(glob.glob(B + "/*.jsonl")):
    t = f.split("/")[-1][:-6]
    if sys.argv[1:] and not any(t.startswith(p) for p in sys.argv[1:]): continue
    rows[t] = [json.loads(l) for l in open(f)]
def agg(rs):
    ac = sum(r["accepted"] or 0 for r in rs); dt = sum(r["draft_tokens"] or 0 for r in rs); dr = sum(r["drafts"] or 0 for r in rs)
    return (ac / dt if dt else None, 1 + ac / dr if dr else None)
for t, rs in rows.items():
    per = [agg([r for r in rs if r["pass"] == p]) for p in sorted({r["pass"] for r in rs})]
    print(t, "rate/pass", [round(a, 4) if a else None for a, _ in per], "len/pass", [round(l, 3) if l else None for _, l in per])
print("-- output hash agreement (prompt, 256 tokens) across passes within server")
for t, rs in rows.items():
    by = collections.defaultdict(set)
    for r in rs: by[r["prompt"]].add(r["out_sha"])
    print(t, "prompts with identical output across passes:", sum(len(v) == 1 for v in by.values()), "/", len(by))
print("-- across servers (first pass), same arm prefix")
arms = collections.defaultdict(list)
for t in rows: arms[t.split("-s")[0]].append(t)
for a, ts in arms.items():
    if len(ts) < 2: continue
    agree = 0
    for i in range(12):
        s = {next(r["out_sha"] for r in rows[t] if r["pass"] == 0 and r["prompt"] == i) for t in ts}
        agree += len(s) == 1
    print(a, len(ts), "servers; prompts with the same output hash on all:", agree, "/ 12")
print("-- per-prompt acceptance (pass 0) by server")
for t, rs in rows.items():
    print(t, [round(r["accept_rate"], 2) if r["accept_rate"] is not None else None for r in rs if r["pass"] == 0])
