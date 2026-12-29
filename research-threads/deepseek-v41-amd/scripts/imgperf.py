"""Speed of image requests, inside the server container. All images are generated: photo = 1920x1080 JPEG, page = 1240x1754 PNG
full of text lines. Every image is new, so no cache helps. One JSON line per cell.
text = a text prompt with about as many tokens as one photo, as the control. gap = longest pause of 8 running text decodes."""
import base64, io, json, os, random, statistics as st, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
def url(im, kind):
    b = io.BytesIO(); im.save(b, kind, **({"quality": 90} if kind == "JPEG" else {})); return f"data:image/{kind.lower()};base64," + base64.b64encode(b.getvalue()).decode()
def photo(r):
    im = Image.frombytes("RGB", (96, 54), r.randbytes(96 * 54 * 3)).resize((1920, 1080), Image.BICUBIC); d = ImageDraw.Draw(im)
    for _ in range(40): x, y = r.randrange(1800), r.randrange(1000); d.ellipse((x, y, x + r.randrange(20, 300), y + r.randrange(20, 300)), fill=tuple(r.randbytes(3)))
    return url(im, "JPEG")
F = ImageFont.load_default(size=20)
def page(r):
    im = Image.new("RGB", (1240, 1754), "white"); d = ImageDraw.Draw(im)
    for i in range(60): d.text((60, 40 + 28 * i), f"Line {i}: shelf {r.randrange(999)} holds {r.randrange(9999)} boxes of part {r.randrange(10**6)}.", fill="black", font=F)
    return url(im, "PNG")
def ask(parts, n, on=None):
    b = {"model": "dsv41", "temperature": 0, "max_tokens": n, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": parts}]}
    t0 = time.perf_counter(); first = None; p = 0
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(b).encode(), HDR), timeout=900) as f:
        for l in f:
            if not l.startswith(b"data: {"): continue
            now = time.perf_counter(); d = json.loads(l[6:])
            if d.get("choices"):
                first = first or now
                if on is not None: on.append(now)
            if d.get("usage"): p = d["usage"]["prompt_tokens"]
    return (first - t0) * 1e3, p, time.perf_counter() - t0
def body(kind, seed):
    r = random.Random(seed); q = {"type": "text", "text": f"[{seed}] Describe this in detail."}
    if kind == "text": return [{"type": "text", "text": f"[{seed}] " + " ".join(str(r.randrange(100, 999)) for _ in range(500))}, q]
    n, f = {"photo": (1, photo), "page": (1, page), "photo4": (4, photo)}[kind]
    return [{"type": "image_url", "image_url": {"url": f(r)}} for _ in range(n)] + [q]
seed = [10 ** 6]
def cell(kind, c, n):
    seeds = range(seed[0], seed[0] + n); seed[0] += n; B = [body(kind, s) for s in seeds]     # built before the clock starts
    t = time.perf_counter()
    with ThreadPoolExecutor(c) as ex: R = list(ex.map(lambda b: ask(b, 64), B))
    w = time.perf_counter() - t; v = sorted(x[0] for x in R)
    return {"kind": kind, "c": c, "n": n, "prompt_tokens": R[0][1], "ttft_ms_p50": round(st.median(v), 1), "ttft_ms_p95": round(v[int(.95 * (n - 1))], 1), "requests_per_s": round(n / w, 2)}
for k in ("text", "photo", "page", "photo4"): cell(k, 4, 8)          # warm
for rep in (1, 2):
    for c, n in ((1, 12), (4, 24), (16, 64)):
        for k in ("text", "photo", "page") + (("photo4",) if c < 16 else ()): print(json.dumps({"rep": rep, **cell(k, c, n)}), flush=True)
marks = [[] for _ in range(8)]; stop = False
def bg(i):
    k = 0
    while not stop: ask([{"type": "text", "text": f"[{i}-{k}] Write a long essay on topic {i * 40 + k}."}], 1500, marks[i]); k += 1
th = [threading.Thread(target=bg, args=(i,), daemon=True) for i in range(8)]; [x.start() for x in th]
while min(map(len, marks)) < 20: time.sleep(0.05)
for k in ("text", "photo", "photo4"):
    B = [body(k, 5 * 10 ** 6 + 100 * len(k) + i) for i in range(12)]; g = []
    for b in B:
        t0 = time.perf_counter(); ask(b, 4); t1 = time.perf_counter(); time.sleep(0.4); m = sorted(x for v in marks for x in v if t0 - .1 <= x <= t1 + .1)
        g.append(max((b - a for a, b in zip(m, m[1:])), default=0) * 1e3)
    print(json.dumps({"kind": k, "beside_decodes": 8, "n": 12, "gap_ms_p50": round(st.median(g), 1), "gap_ms_max": round(max(g), 1)}), flush=True)
stop = True; os._exit(0)
