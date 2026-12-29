"""Gate-code prompts dropped beside 1-9 running decodes, so replay steps take many widths. Logs every bad answer in full."""
import json, os, random, threading, time, urllib.request, collections
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
MIN = float(os.environ.get("NMIN", "10")); stop = time.time() + MIN * 60; lock = threading.Lock(); C = collections.Counter(); want = 4
def call(p, n, t, **kw):
    b = {"model": "dsv41", "temperature": t, "max_tokens": n, "messages": [{"role": "user", "content": p}], **kw}
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(b).encode(), H), timeout=300))
def scall(p, n, t):
    """Streamed: the pieces as they came, finish reason and usage."""
    b = {"model": "dsv41", "temperature": t, "max_tokens": n, "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True, "messages": [{"role": "user", "content": p}]}
    txt = rea = ""; fin = None; use = {}; ids = []; tail = []
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(b).encode(), H), timeout=300) as f:
        for l in f:
            if not l.startswith(b"data: {"): continue
            d = json.loads(l[6:]); use = d.get("usage") or use
            for c in d.get("choices", []):
                x = c["delta"]; txt += x.get("content") or ""; rea += x.get("reasoning") or x.get("reasoning_content") or ""; fin = c.get("finish_reason") or fin; ids += c.get("token_ids") or []; tail.append(c)
    return {"choices": [{"message": {"content": txt, "reasoning": rea}, "finish_reason": fin}], "usage": use, "ids": ids[-40:], "tail": tail[-6:]}
def filler(k):
    i = 0
    while time.time() < stop:
        if k < want: i += 1; call(f"[{k}-{i}] Write a long essay on topic {k*1000+i}.", 400, 0.8, ignore_eos=True)
        else: time.sleep(0.2)
def needle(k):
    i = 0
    while time.time() < stop:
        i += 1; s = k * 100000 + i; r = random.Random(s); code = str(r.randrange(10**5, 10**6)); n = r.choice([200, 200, 900, 2200])
        ls = [f"Item {j}: bin {r.randrange(999)}." for j in range(n)]; ls.insert(r.randrange(n), f"The gate code is {code}."); t = 0 if s % 2 else 0.8
        stream = i % 4 != 0
        try: d = (scall if stream else call)("\n".join(ls) + "\nWhat is the gate code?", 1500, t)
        except Exception as e:
            with lock: C["error"] += 1; print(json.dumps({"error": repr(e)}), flush=True)
            continue
        c = d["choices"][0]; m = c["message"]; txt = m.get("content") or ""
        ok = code in txt.replace(",", "")
        with lock:
            C["n"] += 1; C["finish_" + str(c["finish_reason"])] += 1; C[f"n_t{t}"] += 1; C[f"n_stream{int(stream)}"] += 1; C[f"n_lines{n}"] += 1
            if not ok:
                C["bad"] += 1; C[f"bad_t{t}"] += 1; C[f"bad_stream{int(stream)}"] += 1; C[f"bad_lines{n}"] += 1; C["bad_empty"] += not txt
                print(json.dumps({"bad": s, "t": t, "lines": n, "want": code, "finish": c["finish_reason"], "tokens": d["usage"]["completion_tokens"], "content": txt[-300:], "reasoning_tail": (m.get("reasoning") or m.get("reasoning_content") or "")[-300:], "load": want, "stream": stream, "ids": d.get("ids"), "tail": d.get("tail")}), flush=True)
T = [threading.Thread(target=filler, args=(k,), daemon=True) for k in range(9)] + [threading.Thread(target=needle, args=(k,), daemon=True) for k in (1, 2)]
[t.start() for t in T]; R = random.Random(7)
while time.time() < stop: want = R.randrange(1, 10); time.sleep(8)
[t.join(300) for t in T]; print(json.dumps({"done": dict(C)}), flush=True)
