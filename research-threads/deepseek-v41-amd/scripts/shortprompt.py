"""TTFT of cold random prompts of fixed token counts at concurrency 1, inside the server container.
The lengths are interleaved and the prompts are seeded, so two servers get the same requests. JSON lines, no text."""
import json, os, random, statistics as st, time, urllib.request
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
LENS, WARM, REPS = (300, 500, 700, 1000), 5, 60
TABLE = "/usr/local/lib/python3.14/dist-packages/aiter/ops/triton/configs/gfx942/triton/moe/a16w4/DEFAULT.json"
def ttft(ids):
    b = {"model": "dsv41", "prompt": ids, "temperature": 0, "max_tokens": 2, "ignore_eos": True, "stream": True}
    r = urllib.request.Request("http://127.0.0.1:8000/v1/completions", json.dumps(b).encode(), HDR)
    t, first = time.perf_counter(), None
    with urllib.request.urlopen(r, timeout=600) as f:
        for l in f:
            if first is None and l.startswith(b"data: {"): first = time.perf_counter()
    return (first - t) * 1e3
print(json.dumps({"tuned_row_in_table": "bm16_n5120_k576" in json.load(open(TABLE))}), flush=True)
rnd, got = random.Random(11), {n: [] for n in LENS}
for rep in range(WARM + REPS):
    for n in rnd.sample(LENS, len(LENS)):
        ms = ttft([rnd.randrange(1000, 100000) for _ in range(n)])
        if rep >= WARM: got[n].append(ms)
        time.sleep(0.2)
for n, v in got.items():
    q = st.quantiles(v, n=4)
    print(json.dumps({"tokens": n, "n": len(v), "ttft_ms_p25_p50_p75": [round(x, 2) for x in q]}), flush=True)
