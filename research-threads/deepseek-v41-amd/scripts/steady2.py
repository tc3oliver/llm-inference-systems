"""Output speed while exactly c requests run: a finished request is replaced at once, only the middle WINDOW seconds count.
Lengths differ (200 to 600 tokens, the first ones 1 to 400, the same for every server): with one fixed length a server without
drafts keeps all requests in step, so it takes new prompts in one step where a server with drafts takes them one by one.
Runs inside the server container like sweep.py and takes its prompts. One JSON line a level."""
import json, os, threading, time, urllib.request
src = open(os.environ.get("SWEEP_PY", "/sweep.py")).read().split("med = lambda")[0]; ns = {}; exec(src, ns)
URL = os.environ.get("URL", "http://127.0.0.1:8000/v1/chat/completions"); WINDOW = float(os.environ.get("WINDOW", 30)); WARM = float(os.environ.get("WARM", 8))
def level(c):
    lock = threading.Lock(); ev = []; began = []; state = {"i": 0}; stop = threading.Event(); errors = []
    def work():
        try:
            while not stop.is_set():
                with lock: i = state["i"]; state["i"] += 1
                p = ns["PROMPTS"][i % len(ns["PROMPTS"])]; h = i * 2654435761 % 2**32 % 401; m = 200 + h if i >= c else max(1, h)
                began.append(time.perf_counter())
                body = {"model": "dsv41", "temperature": 0, "max_tokens": m, "ignore_eos": True, "stream": True,
                        "stream_options": {"include_usage": True, "continuous_usage_stats": True}, "messages": [{"role": "user", "content": p}]}
                n = 0
                with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), ns["HDR"]), timeout=900) as f:
                    for line in f:
                        if stop.is_set(): return
                        if not line.startswith(b"data: {"): continue
                        k = (json.loads(line[6:]).get("usage") or {}).get("completion_tokens", 0)
                        if k > n: ev.append((time.perf_counter(), k - n)); n = k
        except Exception as e: errors.append(repr(e)); stop.set()
    t0 = time.perf_counter(); ts = [threading.Thread(target=work) for _ in range(c)]
    for t in ts: t.start()
    stop.wait(WARM + WINDOW); stop.set()
    for t in ts: t.join()
    if errors: raise SystemExit(errors[0])
    third = [sum(k for t, k in ev if a <= t - t0 - WARM < a + WINDOW / 3) / (WINDOW / 3) for a in (0, WINDOW / 3, 2 * WINDOW / 3)]
    print(json.dumps({"c": c, "steady_tok_s": round(sum(third) / 3, 1), "thirds": [round(x, 1) for x in third], "new_requests_s": round(sum(WARM <= t - t0 < WARM + WINDOW for t in began) / WINDOW, 2)}), flush=True)
    time.sleep(3)
for c in [int(x) for x in os.environ.get("LEVELS", "8,16,24,32,48,64").split(",")]: level(c)
