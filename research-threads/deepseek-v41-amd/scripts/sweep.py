"""Natural-text output speed against concurrency, closed loop, inside the server container.
Same prompts for every server, so arms are paired. Three rounds a level, one JSON line a level."""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
TOPICS = ["TCP congestion control", "B-trees", "garbage collection", "virtual memory", "consensus protocols", "compiler optimization",
          "file systems", "public-key cryptography", "database indexing", "operating system scheduling", "hash tables", "distributed tracing",
          "the water cycle", "plate tectonics", "photosynthesis", "the French Revolution", "supply and demand", "vaccines",
          "jet engines", "bridge design", "bread baking", "music theory", "chess openings", "wine making", "ocean currents",
          "the Roman Republic", "electric motors", "camera lenses", "antibiotics", "black holes", "inflation", "machine translation"]
ASKS = ["Explain {} in depth with examples.", "Write a Python program that illustrates {} and comment it."]
PROMPTS = [a.format(t) for a in ASKS for t in TOPICS]
def one(p):
    body = {"model": "dsv41", "temperature": 0, "max_tokens": 400, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": p}]}
    r = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(), HDR)
    t0 = time.perf_counter(); first = None; n = 0
    with urllib.request.urlopen(r, timeout=900) as f:
        for line in f:
            if not line.startswith(b"data: {"): continue
            d = json.loads(line[6:])
            if first is None and d.get("choices"): first = time.perf_counter()
            if d.get("usage"): n = d["usage"]["completion_tokens"]
    end = time.perf_counter()
    return n, first - t0, (end - first) / max(1, n - 1)
med = lambda v: sorted(v)[len(v) // 2]
one(PROMPTS[0])
for c in [int(x) for x in os.environ.get("LEVELS", "1,4,7,8,10,14,16,32,64").split(",")]:
    tok, tpot, ttft = [], [], []
    for k in range(3):
        ps = [PROMPTS[(k * 7 + i) % len(PROMPTS)] for i in range(max(c, 4) if c < 4 else c)]
        t = time.perf_counter()
        with ThreadPoolExecutor(c) as ex: rs = list(ex.map(one, ps))
        tok.append(sum(r[0] for r in rs) / (time.perf_counter() - t)); tpot += [r[2] * 1e3 for r in rs]; ttft += [r[1] * 1e3 for r in rs]
    print(json.dumps({"c": c, "tok_s": round(med(tok), 1), "range": [round(min(tok), 1), round(max(tok), 1)], "ms_per_token": round(med(tpot), 2), "ttft_ms": round(med(ttft))}), flush=True)
