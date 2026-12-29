"""Long prompts beside 0..6 running decodes: each pair hits one replay-batch width. Then greedy references."""
import hashlib, json, os, random, sys, threading, time, urllib.request
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
def stream(prompt, n, on, **kw):
    body = {"model": "dsv41", "temperature": 0, "max_tokens": n, "stream": True, "messages": [{"role": "user", "content": prompt}], **kw}
    text = ""
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(), HDR), timeout=300) as f:
        for l in f:
            if not l.startswith(b"data: {"): continue
            for c in json.loads(l[6:]).get("choices", []):
                d = c["delta"]; text += (d.get("reasoning") or d.get("reasoning_content") or "") + (d.get("content") or ""); on(time.time())
    return text
def long_prompt(seed, lines=2400):
    r = random.Random(seed); return "\n".join([f"Case {r.random()}"] + [f"Item {i}: bin {r.randrange(999)}." for i in range(lines)]) + "\nHow many items are listed?"
def cell(a, seed):
    marks = [[] for _ in range(a)]; ths = []
    texts = {}
    def keep(i, *x, **k): texts[i] = stream(*x, **k)
    for i in range(a):
        ths.append(threading.Thread(target=keep, args=(i, f"[{seed}-{i}] Write a long essay on topic {seed*100+i}.", 900, marks[i].append), kwargs={"ignore_eos": True}, daemon=True)); ths[-1].start()
    while any(len(m) < 15 for m in marks): time.sleep(0.02)
    watch = {"last": time.time(), "on": a > 0}
    t0 = time.time(); first = []
    def poll():                         # tell the host when nothing arrives, for py-spy
        while watch["on"]:
            last = max(m[-1] for m in marks)
            if time.time() - last > 1.8 and time.time() - watch["last"] > 1.0:
                watch["last"] = time.time(); open("/probe/GAP", "w").write(f"a={a} {time.time():.1f}")
            time.sleep(0.05)
    if a: threading.Thread(target=poll, daemon=True).start()
    stream(long_prompt(seed), 4, first.append)
    t1 = time.time(); watch["on"] = False
    for t in ths: t.join()
    allm = sorted(x for m in marks for x in m if t0 - 1 <= x <= t1 + 1)
    gap = max((y - x for x, y in zip(allm, allm[1:])), default=0)
    open('/probe/texts.jsonl', 'a').write(json.dumps({'cell': seed, 'texts': [texts[i] for i in range(a)]}) + '\n')
    return round(gap, 2), round(first[0] - t0, 2)
for a in [int(x) for x in os.environ.get("CELLS", "6 5 4 3 2 1 0").split()]:
    for rep in (0, 1):
        g, ttft = cell(a, a * 10 + rep + 1); print(json.dumps({"decodes": a, "rep": rep, "max_gap_s": g, "long_ttft_s": ttft, "t": round(time.time(), 1)}), flush=True)
ps = ["Explain how a B-tree splits a node.", "Write a Python function that merges two sorted lists.", "What is 57*83? Explain the steps.", "Describe the water cycle in detail.", long_prompt(901), long_prompt(902, 1100)]
for i, p in enumerate(ps):
    t = stream(p, 300, lambda _: None); print(json.dumps({"greedy": i, "sha": hashlib.sha256(t.encode()).hexdigest()[:16], "len": len(t), "head": t[:60]}), flush=True)
