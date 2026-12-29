"""Image input check, inside the server container. All images are generated here. One JSON line per group, no model text.
read: a 6-digit number; count: coloured discs; two: which of two images has more discs; edge: an image across the
8192-token chunk boundary; busy: the same read questions beside 6 running text decodes. Then TTFT by image count."""
import base64, io, json, os, random, statistics as st, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
def png(im):
    b = io.BytesIO(); im.save(b, "PNG"); return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}
def number(r, side=768):
    n = str(r.randrange(100000, 1000000)); im = Image.new("RGB", (side, side), "white")
    ImageDraw.Draw(im).text((r.randrange(20, side // 4), r.randrange(20, side // 2)), n, fill="black", font=ImageFont.load_default(size=side // 8)); return im, n
def discs(r, n, side=768):
    im = Image.new("RGB", (side, side), "white"); d = ImageDraw.Draw(im); cells = r.sample([(x, y) for x in range(4) for y in range(4)], n); s = side // 4
    for x, y in cells: d.ellipse((x * s + s // 5, y * s + s // 5, x * s + s * 4 // 5, y * s + s * 4 // 5), fill=r.choice(["red", "blue", "green", "orange"]))
    return im
def ask(parts, n=2048, on=None, **kw):
    b = {"model": "dsv41", "temperature": 0, "max_tokens": n, "stream": True, "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": parts}], **kw}
    t0 = time.perf_counter(); first = None; txt = ""; p = 0; fin = None
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(b).encode(), HDR), timeout=900) as f:
        for l in f:
            if not l.startswith(b"data: {"): continue
            d = json.loads(l[6:])
            for c in d.get("choices", []):
                q = c["delta"]; t = q.get("content") or ""
                if first is None and (t or q.get("reasoning") or q.get("reasoning_content")): first = time.perf_counter()
                txt += t; fin = c.get("finish_reason") or fin
            if d.get("usage"): p = d["usage"]["prompt_tokens"]
            if on: on()
    return {"ttft": ((first or time.perf_counter()) - t0) * 1e3, "text": txt, "prompt": p, "finish": fin}
T = lambda s: {"type": "text", "text": s}
READ = T("What number is written in the image? Answer with the digits only.")
def read(seed): im, n = number(random.Random(seed)); a = ask([png(im), READ]); return n in a["text"], a
def count(seed):
    r = random.Random(seed); n = r.randrange(2, 10); a = ask([png(discs(r, n)), T("How many discs are in the image? Answer with one number.")]); return a["text"].strip().strip(".*") == str(n), a
def two(seed):
    r = random.Random(seed); x, y = r.sample(range(2, 10), 2); a = ask([png(discs(r, x)), png(discs(r, y)), T("Which image has more discs? Answer with 'first' or 'second' only.")])
    return ("first" if x > y else "second") in a["text"].lower() and ("second" if x > y else "first") not in a["text"].lower(), a
def edge(seed):     # about 12 tokens a line; the start moves so that the image crosses the 8192 boundary at different points
    r = random.Random(seed); im, n = number(r); pad = "\n".join(f"Record {i}: shelf {r.randrange(99)} holds {r.randrange(999)} boxes." for i in range(648 + 3 * (seed % 12)))
    a = ask([T(pad), png(im), READ]); return n in a["text"], a
def group(name, f, seeds, par=4):
    with ThreadPoolExecutor(par) as ex: R = list(ex.map(f, seeds))
    print(json.dumps({"group": name, "n": len(R), "correct": sum(o for o, _ in R), "at_limit": sum(a["finish"] == "length" for _, a in R), "prompt_tokens_min_max": [min(a["prompt"] for _, a in R), max(a["prompt"] for _, a in R)]}), flush=True)
group("read", read, range(40)); group("count", count, range(100, 140)); group("two", two, range(200, 230)); group("edge", edge, range(300, 336))
stop = False; marks = [0] * 6
def bg(i):
    k = 0
    while not stop:
        ask([T(f"[{i}-{k}] Write a long essay on topic {i * 50 + k}.")], 2000, lambda: marks.__setitem__(i, marks[i] + 1), ignore_eos=True); k += 1
th = [threading.Thread(target=bg, args=(i,), daemon=True) for i in range(6)]; [t.start() for t in th]
while min(marks) < 20: time.sleep(0.05)
group("busy_read", read, range(400, 440)); group("busy_edge", edge, range(500, 536)); stop = True; [t.join() for t in th]
for k, side in ((0, 0), (1, 512), (1, 1024), (4, 1024)):
    v = []
    for rep in range(13):
        r = random.Random(9000 + 100 * k + side + rep); im = [png(number(r, side)[0]) for _ in range(k)]
        a = ask(im + [T(f"[{rep}-{side}-{k}] Describe what you see." if k else f"[{rep}] Describe the number {r.randrange(10**9)}.")], 2)
        if rep >= 3: v.append(a["ttft"]); p = a["prompt"]
    print(json.dumps({"images": k, "side": side, "prompt_tokens": p, "ttft_ms_p50": round(st.median(v), 1), "ttft_ms_max": round(max(v), 1), "n": len(v)}), flush=True)
os._exit(0)
