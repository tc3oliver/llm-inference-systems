"""Cost of a 37-row replay step: 6 running decodes (5 fixed drafts) beside repeated long prompts, inside the server container.
Runs the width a few times first, so every kernel exists. Then REPS long prompts of ~29K tokens (4 chunks at 8192):
the gaps between output chunks while a prompt is in prefill are the mixed steps. One JSON line per prompt, then a summary."""
import json, os, random, statistics as st, threading, time, urllib.request
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
REPS, N = int(os.environ.get("REPS", "30")), 6
def stream(p, n, on):
    b = {"model": "dsv41", "temperature": 0, "max_tokens": n, "ignore_eos": True, "stream": True, "messages": [{"role": "user", "content": p}]}
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(b).encode(), HDR), timeout=900) as f:
        for l in f:
            if l.startswith(b"data: {"): on(time.perf_counter())
def longp(seed):
    r = random.Random(seed); return "\n".join([f"Case {r.random()}"] + [f"Item {i}: bin {r.randrange(999)}." for i in range(2900)]) + "\nHow many items are listed?"
marks = [[] for _ in range(N)]; stop = False
def decode(i):
    k = 0
    while not stop: stream(f"[{i}-{k}] Write a long essay on topic {i * 100 + k}.", 4000, marks[i].append); k += 1
for i in range(N): threading.Thread(target=decode, args=(i,), daemon=True).start()
while any(len(m) < 20 for m in marks): time.sleep(0.05)
allg, tt = [], []
for r in range(REPS + 3):
    first = []; t0 = time.perf_counter(); stream(longp(5000 + r), 2, first.append); t1 = first[0]
    m = sorted(x for v in marks for x in v if t0 <= x <= t1)
    g = sorted((b - a) * 1e3 for a, b in zip(m, m[1:]) if (b - a) > 0.05)   # mixed steps; decode-only steps are ~6 ms
    if r >= 3: allg += g; tt.append((t1 - t0) * 1e3)
    print(json.dumps({"rep": r - 2, "mixed_step_ms": [round(x, 1) for x in g], "ttft_ms": round((t1 - t0) * 1e3, 1)}), flush=True); time.sleep(0.5)
q = st.quantiles(allg, n=4)
print(json.dumps({"n_steps": len(allg), "mixed_step_ms_p25_p50_p75": [round(x, 2) for x in q], "ttft_ms_p50": round(st.median(tt), 1)}), flush=True); os._exit(0)
