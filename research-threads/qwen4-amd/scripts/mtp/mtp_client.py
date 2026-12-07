#!/usr/bin/env python3
"""MTP acceptance variance client. One request at a time (c=1), temperature 0, fixed prompt set; spec-decode counter deltas per request.
Writes JSONL, no prompt/completion text (sha256 prefix only).
usage: mtp_client.py PORT OUT.jsonl TAG [--passes 3] [--max-tokens 256]"""
import sys, json, hashlib, urllib.request, time
port, out, tag = sys.argv[1:4]
passes = int(sys.argv[sys.argv.index("--passes") + 1]) if "--passes" in sys.argv else 3
mx = int(sys.argv[sys.argv.index("--max-tokens") + 1]) if "--max-tokens" in sys.argv else 256
U = f"http://localhost:{port}"
def post(body):
    r = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))
def metrics():
    t = urllib.request.urlopen(U + "/metrics", timeout=30).read().decode(); d = {}
    for l in t.splitlines():
        if l.startswith("vllm:spec_decode") and "{" in l:
            k = l.split("{")[0].replace("_total", ""); d[k] = d.get(k, 0) + float(l.rsplit(" ", 1)[1])
    return d
sha = lambda s: hashlib.sha256((s or "").encode()).hexdigest()[:12]
P = [f"Write a short Python function number {i} that parses a CSV line and explain it." for i in range(4)] + \
    [f"Explain in a few paragraphs how topic {t} works." for t in ("TCP congestion control", "B-tree insertion", "garbage collection", "the Linux page cache")] + \
    [f"Write a C function that {t}, then describe its complexity." for t in ("reverses a linked list", "merges two sorted arrays", "computes a hash of a string", "finds the median of three numbers")]
name = "qwen4"
for p in range(passes):
    for i, q in enumerate(P):
        m0 = metrics(); t0 = time.time()
        r = post({"model": name, "messages": [{"role": "user", "content": q}], "max_tokens": mx, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        dt = time.time() - t0; m1 = metrics(); d = {k: m1.get(k, 0) - m0.get(k, 0) for k in m1}
        dr, ac, dtk = d.get("vllm:spec_decode_num_drafts"), d.get("vllm:spec_decode_num_accepted_tokens"), d.get("vllm:spec_decode_num_draft_tokens")
        row = {"tag": tag, "pass": p, "prompt": i, "completion_tokens": r["usage"]["completion_tokens"], "out_sha": sha(r["choices"][0]["message"].get("content")), "finish": r["choices"][0]["finish_reason"],
               "drafts": dr, "draft_tokens": dtk, "accepted": ac, "accept_rate": (ac / dtk) if dtk else None, "mean_accepted_length": (1 + ac / dr) if dr else None, "latency_s": round(dt, 3)}
        open(out, "a").write(json.dumps(row) + "\n")
