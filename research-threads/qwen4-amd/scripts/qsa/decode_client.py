"""Streamed decode timing against an OpenAI-compatible server (stdlib only).

Each request is a seeded synthetic prompt of about --ctx tokens (word salad from a small
vocabulary; never stored), greedy, `ignore_eos`, --max-tokens output tokens. Concurrency c
sends c requests at once with different seeds. Per request it records prompt and completion
token counts from the server's usage, time to first token, and decode time per output token
(TPOT, from the first to the last streamed chunk). Writes one JSON line per request and one
summary line per (arm, round, concurrency).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
import urllib.request

WORDS = ("alpha beta gamma delta kernel tensor shard queue cache vector matrix "
         "router expert token block page index scale shift merge split carry").split()


def prompt(seed: int, n_words: int) -> str:
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n_words))


def one(url, model, text, max_tokens, out):
    body = {"model": model, "prompt": text, "max_tokens": max_tokens, "temperature": 0,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    stamps, usage = [], None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("choices") and ev["choices"][0].get("text"):
                stamps.append(time.perf_counter())
    n = usage.get("completion_tokens") if usage else None
    out.update(prompt_tokens=usage.get("prompt_tokens") if usage else None,
               completion_tokens=n, chunks=len(stamps),
               ttft_s=(stamps[0] - t0) if stamps else None,
               tpot_ms=((stamps[-1] - stamps[0]) * 1000 / (n - 1)) if stamps and n and n > 1 else None,
               e2e_s=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--ctx-words", type=int, default=30000)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--conc", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "a") as f:
        for c in a.conc:
            recs = []
            for rep in range(a.reps):
                outs = [dict() for _ in range(c)]
                seeds = [a.seed_base + 100000 * a.round + 1000 * c + 10 * rep + i for i in range(c)]
                th = [threading.Thread(target=one, args=(a.url, a.model, prompt(s, a.ctx_words),
                                                         a.max_tokens, o))
                      for s, o in zip(seeds, outs)]
                for t in th:
                    t.start()
                for t in th:
                    t.join()
                for i, o in enumerate(outs):
                    rec = {"kind": "request", "arm": a.arm, "round": a.round, "conc": c,
                           "rep": rep, "slot": i, **o}
                    f.write(json.dumps(rec) + "\n")
                    recs.append(rec)
            tp = [r["tpot_ms"] for r in recs if r.get("tpot_ms") is not None]
            summ = {"kind": "summary", "arm": a.arm, "round": a.round, "conc": c,
                    "requests": len(recs), "tpot_ms_median": statistics.median(tp) if tp else None,
                    "prompt_tokens_median": statistics.median(
                        [r["prompt_tokens"] for r in recs if r.get("prompt_tokens")] or [0]) or None}
            f.write(json.dumps(summ) + "\n")
            f.flush()
            print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
