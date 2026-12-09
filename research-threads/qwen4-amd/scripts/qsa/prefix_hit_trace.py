"""Prefix-cache-hit TTFT and one profiled hit, against a server started with
--profiler-config (torch profiler). Stdlib only; prompts come from seeds and are never stored.

usage: prefix_hit_trace.py --url URL --arm ARM --round R --out OUT_JSONL [--reps 4] [--prefix-words 16000]
       [--suffix-words 2000] [--seed-base N] [--profile]

Per rep: send P+S (cold), then P+S again (hit; recomputes the tail after P's full blocks).
With --profile, one more cold/hit pair runs after the reps, with /start_profile and /stop_profile
around the hit request only. Rows as scenarios_client.py `prefix` rows plus `profiled`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenarios_client import prompt, request


def post(url):
    urllib.request.urlopen(urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"}),
                           timeout=600).read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--round", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=4); ap.add_argument("--prefix-words", type=int, default=16000)
    ap.add_argument("--suffix-words", type=int, default=2000); ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--profile", action="store_true", default=True)
    ap.add_argument("--no-profile", dest="profile", action="store_false")
    a = ap.parse_args()
    base = a.seed_base + 1000 * a.round

    def pair(rep, profiled):
        text = prompt(base + 700_000 + rep, a.prefix_words) + " " + prompt(base + 800_000 + rep, a.suffix_words)
        rows = []
        for which in ("cold", "hit"):
            if profiled and which == "hit":
                post(a.url + "/start_profile")
            o = request(a.url, text, 64, {})
            if profiled and which == "hit":
                post(a.url + "/stop_profile")
            rows.append({"mode": "prefix", "arm": a.arm, "round": a.round, "rep": rep, "which": which,
                         "profiled": profiled and which == "hit", **o})
        rows[1]["same_text_as_cold"] = rows[0]["text_sha256"] == rows[1]["text_sha256"]
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
                print(json.dumps({k: r[k] for k in ("arm", "round", "rep", "which", "profiled", "ttft_s", "cached_tokens")}))

    for rep in range(a.reps):
        pair(rep, False)
    if a.profile:
        pair(a.reps, True)


if __name__ == "__main__":
    main()
