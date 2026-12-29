"""Time to first token of one request at a time, inside the server container (CLIENT=ttft).
Cold cells: random text, distinct for every request. Cached cell: one 20000-token prefix, then 1500 new tokens each time.
Same text for every server, so arms are paired; on a second run of one server set another SEED, else the cache is warm.
One uncounted request a cell. One JSON line a cell: median, min, max in ms; cached = share of prompt tokens the prefix cache served."""
import json, os, random, time, urllib.request
URL = os.environ.get("URL", "http://127.0.0.1:8000"); HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
N, SEED, BUDGET = int(os.environ.get("N", 12)), os.environ.get("SEED", "0"), float(os.environ.get("BUDGET", 110))
COLD = [int(x) for x in os.environ.get("SIZES", "300,700,1000,2000,8000,32000").split(",")]; PREFIX, NEW = 20000, 1500
W = """river mountain window garden silver engine letter bridge planet summer winter market doctor forest island kitchen music number
orange paper queen rabbit school table umbrella village water yellow zebra anchor button candle desert evening father guitar harbor
insect jacket ladder mirror needle ocean pencil quarter rocket shadow ticket valley wagon answer bottle circle dragon energy flower""".split()
def words(key, n): r = random.Random(f"{SEED}/{key}"); return " ".join(r.choice(W) for _ in range(n))
def metrics():
    v = {"queries": 0.0, "hits": 0.0}
    with urllib.request.urlopen(urllib.request.Request(URL + "/metrics", headers=HDR), timeout=30) as f:
        for l in f.read().decode().splitlines():
            for k in v:
                if l.startswith(f"vllm:prefix_cache_{k}_total"): v[k] += float(l.rsplit(" ", 1)[1])
    return v["queries"], v["hits"]
def ask(prompt):
    body = {"model": "dsv41", "prompt": prompt, "temperature": 0, "max_tokens": 4, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    r = urllib.request.Request(URL + "/v1/completions", json.dumps(body).encode(), HDR); first = None; n = 0; t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=900) as f:
        for line in f:
            if not line.startswith(b"data: {"): continue
            now = time.perf_counter(); d = json.loads(line[6:])
            if "error" in d: raise SystemExit(f"server error: {d['error']}")
            if first is None and d.get("choices"): first = now
            if d.get("usage"): n = d["usage"]["prompt_tokens"]
    if first is None: raise SystemExit("no token came back")
    return (first - t0) * 1e3, n
def med(v): v = sorted(v); return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2
start = time.perf_counter(); per_word = ask(words("calibrate", 1000))[1] / 1000
def cell(name, prompt):   # prompt(i) is the i-th prompt; i = -1 is not counted
    ask(prompt(-1)); q0, h0 = metrics(); ms, toks = [], []
    for i in range(N):
        if len(ms) >= 3 and time.perf_counter() - start > BUDGET: break
        t, n = ask(prompt(i)); ms.append(t); toks.append(n)
    time.sleep(0.5); q, h = metrics()
    print(json.dumps({"cell": name, "n": len(ms), "prompt_tokens": round(med(toks)), "ttft_ms": round(med(ms), 1), "min": round(min(ms), 1), "max": round(max(ms), 1),
                      "cached": round((h - h0) / (q - q0), 3) if q > q0 else None}), flush=True)
for s in COLD: cell(f"cold-{s}", lambda i: words(f"cold/{s}/{i}", round(s / per_word)))
prefix = words("prefix", round(PREFIX / per_word)); ask(prefix)
cell(f"cached-{PREFIX}+{NEW}", lambda i: prefix + " " + words(f"new/{i}", round(NEW / per_word)))
