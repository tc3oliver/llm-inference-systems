"""soak.py plus images: one request in five carries 1 or 5 generated images with a checked answer.
Mixed load for MINUTES (default 25), inside the server container. Fails on a stall, an error or a wrong answer.
Concurrency changes every 20-40 s so that steps cross the 6, 12 and 42 row limits in both directions."""
import base64, io, json, os, random, sys, threading, time, urllib.request
from PIL import Image, ImageDraw, ImageFont
sys.argv = ["soak"]; HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
MIN = float(os.environ.get("MINUTES", "25")); STALL = 90
rnd = random.Random(1); stop = time.time() + MIN * 60; want = 1; live = 0; last = time.time()
stat = {"image_requests": 0, "images": 0, "image_wrong": 0, "requests": 0, "tokens": 0, "wrong": 0, "length_stops": 0, "errors": 0, "max_gap_s": 0.0}; lock = threading.Lock()
def number(r):
    n = str(r.randrange(100000, 1000000)); w, h = r.choice([(640, 480), (1024, 1024), (1920, 1080), (1512, 1092)]); im = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(im).text((r.randrange(10, w // 3), r.randrange(10, h // 2)), n, fill="black", font=ImageFont.load_default(size=h // 9)); b = io.BytesIO(); im.save(b, "PNG")
    return n, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}
def prompt(r):
    if r.random() < 0.2:
        N = [number(r) for _ in range(r.choice([1, 1, 5]))]; i = r.randrange(len(N))
        return [x for _, x in N] + [{"type": "text", "text": f"What number is written in image {i + 1} of {len(N)}? Reply with only the number."}], N[i][0], 6000
    k = r.random()
    if k < 0.4:
        a, b = r.randrange(12, 99), r.randrange(12, 99); return f"What is {a}*{b}? Reply with only the number.", str(a * b), 6000
    if k < 0.85: return f"Write about topic number {r.randrange(10**6)}: {r.choice(['rivers','compilers','trade','optics','music'])}. Be detailed.", None, r.choice([64, 300, 900])
    code = str(r.randrange(10**5, 10**6)); n = r.choice([200, 900, 2200]); ls = [f"Item {i}: bin {r.randrange(999)}." for i in range(n)]
    ls.insert(r.randrange(n), f"The gate code is {code}."); return "\n".join(ls) + "\nWhat is the gate code?", code, 6000
def run(seed):
    global live, last
    p, exp, n = prompt(random.Random(seed))
    body = {"model": "dsv41", "temperature": 0 if seed % 2 else 0.8, "max_tokens": n, "stream": True, "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": p}]}
    text = ""; fin = None; img = isinstance(p, list)
    if img:
        with lock: stat["image_requests"] += 1; stat["images"] += len(p) - 1
    try:
        with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(), HDR), timeout=300) as f:
            for line in f:
                if not line.startswith(b"data: {"): continue
                d = json.loads(line[6:]); now = time.time()
                with lock:
                    stat["max_gap_s"] = max(stat["max_gap_s"], round(now - last, 1)); last = now
                    if d.get("usage"): stat["tokens"] += d["usage"]["completion_tokens"]
                for c in d.get("choices", []): text += c["delta"].get("content") or ""; fin = c.get("finish_reason") or fin
        if exp and fin == "length":
            with lock: stat["length_stops"] += 1
        elif exp and exp not in text.replace(",", ""):
            with lock: stat["wrong"] += 1; stat["image_wrong"] += img
            print(json.dumps({"wrong": p[-1]["text"] if img else p[-80:], "want": exp, "got": text[-120:], "seed": seed, "finish": fin}), flush=True)
    except Exception as e:
        with lock: stat["errors"] += 1
        print(json.dumps({"error": repr(e)}), flush=True)
    with lock: stat["requests"] += 1; live -= 1
seed = 0; change = 0; mark = time.time()
while time.time() < stop:
    if time.time() > change: want = rnd.choice([1, 1, 2, 3, 6, 7, 8, 9, 16, 40]); change = time.time() + rnd.uniform(20, 40)
    while live < want:
        with lock: live += 1
        seed += 1; threading.Thread(target=run, args=(seed,), daemon=True).start()
    if time.time() - last > STALL: print(json.dumps({"STALL": round(time.time() - last), "live": live, **stat}), flush=True); os._exit(2)
    if time.time() - mark > 120: mark = time.time(); print(json.dumps({"min_left": round((stop - mark) / 60, 1), "live": live, **stat}), flush=True)
    time.sleep(0.05)
t = time.time()
while live and time.time() - t < 200: time.sleep(0.5)
print(json.dumps({"done": True, "unfinished": live, **stat}), flush=True); os._exit(1 if stat["errors"] or live else 0)
