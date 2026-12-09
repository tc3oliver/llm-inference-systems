"""Prefill scenarios against an OpenAI-compatible server (stdlib only).

- `ttft`: one request at a time, seeded word-salad prompts of each length, 1 output token.
- `mixed`: `--decoders` streams with 1,024-word prompts decode 512 tokens; once they are
  decoding, one long prompt arrives. Records the long prompt's TTFT and each stream's
  TPOT over the whole run.
- `prefix`: a prompt P+S is sent twice with 64 greedy output tokens. The second request
  hits the prefix cache for P's full blocks and recomputes the rest. Records both TTFTs
  and whether the two completions are identical (only the SHA-256 of the text is kept).

Prompts are generated from a seed and never stored. Writes one JSON line per measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import threading
import time
import urllib.request

WORDS = ("alpha beta gamma delta kernel tensor shard queue cache vector matrix "
         "router expert token block page index scale shift merge split carry").split()


def prompt(seed: int, n_words: int) -> str:
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n_words))


def request(url, text, max_tokens, out):
    body = {"model": "qwen4", "prompt": text, "max_tokens": max_tokens, "temperature": 0,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    stamps, usage, chunks = [], None, []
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
                chunks.append(ev["choices"][0]["text"])
    n = usage.get("completion_tokens") if usage else None
    out.update(prompt_tokens=usage.get("prompt_tokens") if usage else None,
               cached_tokens=((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
               completion_tokens=n, ttft_s=(stamps[0] - t0) if stamps else None,
               tpot_ms=((stamps[-1] - stamps[0]) * 1000 / (n - 1)) if stamps and n and n > 1 else None,
               text_sha256=hashlib.sha256("".join(chunks).encode()).hexdigest())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--modes", nargs="+", default=["ttft", "mixed", "prefix"])
    ap.add_argument("--ttft-words", type=int, nargs="+", default=[8192, 32000, 64000, 128000])
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--decoders", type=int, default=8)
    ap.add_argument("--mixed-words", type=int, default=16000)
    ap.add_argument("--prefix-words", type=int, default=16000)
    ap.add_argument("--suffix-words", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = 1_000_000 * a.round
    with open(a.out, "a") as f:
        def emit(rec):
            rec = {"arm": a.arm, "round": a.round, **rec}
            f.write(json.dumps(rec) + "\n")
            f.flush()

        if "ttft" in a.modes:
            for w in a.ttft_words:
                for rep in range(a.reps + 1):  # rep 0 is a warm-up
                    o = request(a.url, prompt(base + 1000 * w + rep, w), 1, {})
                    emit({"mode": "ttft", "words": w, "rep": rep, "warmup": rep == 0, **o})
        if "mixed" in a.modes:
            for rep in range(a.reps):
                outs = [dict() for _ in range(a.decoders)]
                th = [threading.Thread(target=request, args=(
                    a.url, prompt(base + 500_000 + 100 * rep + i, 1024), 512, o))
                    for i, o in enumerate(outs)]
                for t in th:
                    t.start()
                time.sleep(3.0)  # the streams are past their prefills and decoding
                long = request(a.url, prompt(base + 600_000 + rep, a.mixed_words), 1, {})
                for t in th:
                    t.join()
                emit({"mode": "mixed", "rep": rep, "role": "long", "words": a.mixed_words, **long})
                for i, o in enumerate(outs):
                    emit({"mode": "mixed", "rep": rep, "role": "decoder", "slot": i, **o})
        if "prefix" in a.modes:
            for rep in range(a.reps):
                text = prompt(base + 700_000 + rep, a.prefix_words) + " " + prompt(
                    base + 800_000 + rep, a.suffix_words)
                first = request(a.url, text, 64, {})
                second = request(a.url, text, 64, {})
                emit({"mode": "prefix", "rep": rep, "which": "cold", **first})
                emit({"mode": "prefix", "rep": rep, "which": "hit", **second,
                      "same_text_as_cold": first["text_sha256"] == second["text_sha256"]})


if __name__ == "__main__":
    main()
