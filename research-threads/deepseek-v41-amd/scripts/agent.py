"""Multi-turn agent-shaped load, inside the server container. All text is synthetic.
A session: shared system prompt (~6K tokens) + its own files (~DOC tokens), then TURNS turns. Each turn sends the whole
history, streams up to 300 tokens, then adds the reply and a tool result (~1.2K tokens) after a 0.5-2 s tool delay.
One JSON line per level: TTFT of the first and of later turns, tokens not served from the prefix cache, decode speed."""
import json, os, random, sys, threading, time, urllib.request
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
TURNS, DOC = int(os.environ.get("TURNS", "6")), int(os.environ.get("DOC", "16000"))
W = "index buffer cursor parser token cache frame socket worker queue batch layer route shard lease probe merge patch trace epoch".split()
def text(r, n):          # about n tokens of code-like lines
    out = []
    for i in range(n // 16): out.append(f"def {r.choice(W)}_{r.choice(W)}_{r.randrange(999)}({r.choice(W)}): return {r.choice(W)}.{r.choice(W)}({r.randrange(999)})")
    return "\n".join(out)
SYS = "You are a coding agent. Tool reference:\n" + text(random.Random(0), 6000)
def metrics():
    r = urllib.request.Request("http://127.0.0.1:8000/metrics", headers=HDR); v = {}
    for l in urllib.request.urlopen(r, timeout=30).read().decode().splitlines():
        for k in ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total"):
            if l.startswith(k): v[k] = v.get(k, 0) + float(l.rsplit(" ", 1)[1])
    return v.get("vllm:prefix_cache_queries_total", 0), v.get("vllm:prefix_cache_hits_total", 0)
def ask(msgs):
    b = {"model": "dsv41", "temperature": 0, "max_tokens": 300, "stream": True, "stream_options": {"include_usage": True}, "messages": msgs}
    t0 = time.perf_counter(); first = last = None; gap = 0; n = p = 0; txt = rea = ""
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(b).encode(), HDR), timeout=900) as f:
        for line in f:
            if not line.startswith(b"data: {"): continue
            d = json.loads(line[6:]); now = time.perf_counter()
            for c in d.get("choices", []):
                t = c["delta"].get("content") or ""; q = c["delta"].get("reasoning_content") or c["delta"].get("reasoning") or ""
                if t or q:
                    if first is None: first = now
                    else: gap = max(gap, now - last)
                    last = now
                txt += t; rea += q
            if d.get("usage"): n = d["usage"]["completion_tokens"]; p = d["usage"]["prompt_tokens"]
    first = first or time.perf_counter(); last = last or first
    return {"ttft": first - t0, "n": n, "prompt": p, "tpot": (last - first) / max(1, n - 1), "gap": gap}, txt, rea
def session(seed, out, err):
    r = random.Random(seed); time.sleep(r.uniform(0, 1.0))
    m = [{"role": "system", "content": SYS}, {"role": "user", "content": text(r, DOC) + "\nReview this code and plan the refactor step by step."}]
    try:
        for t in range(TURNS):
            s, txt, rea = ask(m); s["turn"] = t; out.append(s)
            m += [{"role": "assistant", "content": txt or "Reading the next file."}, {"role": "user", "content": "Tool result:\n" + text(r, 1200) + "\nContinue."}]
            time.sleep(r.uniform(0.5, 2.0))
    except Exception as e: err.append(repr(e))
q = lambda v, p: round(sorted(v)[min(len(v) - 1, int(p * len(v)))], 4) if v else None
ask([{"role": "system", "content": SYS}, {"role": "user", "content": "Hello."}])
seed = int(os.environ.get("SEED", "1")) * 100000
for c in [int(x) for x in os.environ.get("AGENTS", "1,4,8,16,32").split(",")]:
    for rep in range(int(os.environ.get("REPS", "2"))):
        seed += 1000; out, err = [], []; a = metrics(); t = time.perf_counter()
        th = [threading.Thread(target=session, args=(seed + i, out, err)) for i in range(c)]
        [x.start() for x in th]; [x.join() for x in th]; wall = time.perf_counter() - t; b = metrics()
        f = [s for s in out if s["turn"] == 0]; l = [s for s in out if s["turn"]]
        print(json.dumps({"agents": c, "rep": rep + 1, "errors": len(err), "ttft_first_p50": q([s["ttft"] for s in f], .5), "ttft_later_p50": q([s["ttft"] for s in l], .5), "ttft_later_p95": q([s["ttft"] for s in l], .95),
            "prompt_later_p50": q([s["prompt"] for s in l], .5), "uncached_per_request": round(((b[0] - a[0]) - (b[1] - a[1])) / max(1, len(out))), "hit_rate": round((b[1] - a[1]) / max(1, b[0] - a[0]), 4),
            "tpot_ms_p50": q([s["tpot"] * 1e3 for s in out], .5), "gap_p95_s": q([s["gap"] for s in out], .95), "gap_max_s": q([s["gap"] for s in out], 1), "tok_s": round(sum(s["n"] for s in out) / wall, 1), "err": err[:1]}), flush=True)
