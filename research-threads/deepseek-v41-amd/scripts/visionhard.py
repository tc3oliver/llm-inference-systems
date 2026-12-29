"""Hard image questions with exact answers, inside the server container (CLIENT=visionhard, server started with VLM=1).
All images are drawn here from fixed seeds: the same questions for every server. Temperature 0, no thinking (EFFORT=low|high turns it on).
read: a faint small string; table: one cell; chart: the height of one bar; count: overlapping equal discs; spatial: a neighbour in a grid
of shapes; diff: the one cell that differs between two images. Levels 1-3 get harder. These prompts stay under 512 tokens, so all their
rows run in steps below 1024 rows. big: tables in a prompt above 1024 rows, with over 128 tokens of text after the image, so the last
128 rows, which some layers run alone, hold no image either: a control. eight: the six kinds again, 8 requests at once.
One JSON line a group and level; each question's answer and logprobs go to /tmp/visionhard.jsonl.
Compare two servers on the host: python3 visionhard.py A/visionhard-text.jsonl B/visionhard-text.jsonl"""
import json, math, os, random, re, sys, time
def mcnemar(b, c):      # exact, two-sided
    n = b + c; return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
def compare(pa, pb):
    A, B = ({(d["group"], d["level"], d["i"]): d for d in map(json.loads, open(p))} for p in (pa, pb)); both = [k for k in A if k in B and "finish" in A[k] and "finish" in B[k]]
    if other := [k for k in both if A[k]["sha"] != B[k]["sha"]]: sys.exit(f"not the same questions: {len(other)} differ, first {other[0]}")
    def row(name, level, keys):
        x, y = [A[k]["ok"] for k in keys], [B[k]["ok"] for k in keys]; b, c = sum(p and not q for p, q in zip(x, y)), sum(q and not p for p, q in zip(x, y))
        print(json.dumps({"group": name, "level": level, "pairs": len(keys), "right_A": sum(x), "right_B": sum(y), "only_A": b, "only_B": c, "p": round(mcnemar(b, c), 5), "same_answer": sum(A[k]["got"] == B[k]["got"] for k in keys)}))
    groups = list(dict.fromkeys(k[0] for k in both))
    for g in groups:
        for l in (1, 2, 3): row(g, l, [k for k in both if k[:2] == (g, l)])
        row(g, "all", [k for k in both if k[0] == g])
    row("affected: all but big and eight", "all", [k for k in both if k[0] not in ("big", "eight")]); row("everything but big", "all", [k for k in both if k[0] != "big"])
    print(json.dumps({"unpaired": len(set(A) | set(B)) - len(both)}))
if __name__ == "__main__" and len(sys.argv) == 3: compare(*sys.argv[1:]); sys.exit()

import base64, hashlib, io, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
URL = os.environ.get("URL", "http://127.0.0.1:8000"); HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("VLLM_API_KEY", "")}
N, BIG, EIGHT = (int(os.environ.get(k, v)) for k, v in (("N", 24), ("BIG", 16), ("EIGHT", 24))); BUDGET, EFFORT = float(os.environ.get("BUDGET", 210)), os.environ.get("EFFORT", "")
OUT = "/tmp/visionhard.jsonl"; SIDE = 756       # 18 x 18 cells of 42 pixels, one token each
font = lambda s: ImageFont.load_default(size=s)
def canvas(w=SIDE, h=None, c="white"): im = Image.new("RGB", (w, h or w), c); return im, ImageDraw.Draw(im)
def read(r, l):
    size, ink, noise = ((20, 150, 0), (15, 175, 6), (12, 195, 10))[l - 1]; s = "".join(r.choice("ABCDEFGHJKLMNPQRTUVWXY346789") for _ in range(8)); im, d = canvas()
    if noise: im = Image.frombytes("L", im.size, r.randbytes(SIDE * SIDE).translate(bytes(255 - k * 2 * noise // 256 for k in range(256)))).convert("RGB"); d = ImageDraw.Draw(im)
    d.text((r.randrange(30, SIDE - 200), r.randrange(30, SIDE - 50)), s, fill=(ink,) * 3, font=font(size)); return [im], "The image shows one faint string of 8 capital letters and digits. Write that string only.", s
def table(r, l, side=SIDE, grid=((10, 8), (15, 11), (21, 15))):
    rows, cols = grid[l - 1]; im, d = canvas(side); cw, ch = side / (cols + 1), side / (rows + 1); f = font(int(min(ch * 0.62, cw * 0.42))); v = [[r.randrange(100, 1000) for _ in range(cols)] for _ in range(rows)]
    put = lambda x, y, s, c="black": d.text(((x + 0.5) * cw, (y + 0.5) * ch), s, fill=c, font=f, anchor="mm")
    for x in range(cols): put(x + 1, 0, chr(65 + x), "blue")
    for y in range(rows):
        put(0, y + 1, str(y + 1), "blue")
        for x in range(cols): put(x + 1, y + 1, str(v[y][x]))
    for x in range(cols + 1): d.line((x * cw, 0, x * cw, side), fill=(210,) * 3)
    for y in range(rows + 1): d.line((0, y * ch, side, y * ch), fill=(210,) * 3)
    y, x = r.randrange(rows), r.randrange(cols); return [im], f"What number is in row {y + 1}, column {chr(65 + x)} of the table? Answer with the number only.", str(v[y][x])
def chart(r, l):
    n, step, grid = ((8, 5, 10), (12, 2, 10), (16, 1, 20))[l - 1]; im, d = canvas(); x0, y0, h = 60, SIDE - 50, SIDE - 90; v = [r.randrange(5 // step + 1, 100 // step) * step for _ in range(n)]; w = (SIDE - x0 - 20) / n
    for t in range(0, 101, grid): y = y0 - h * t / 100; d.line((x0, y, SIDE - 20, y), fill=(200,) * 3); d.text((x0 - 8, y), str(t), fill="black", font=font(18), anchor="rm")
    for k, a in enumerate(v): d.rectangle((x0 + (k + 0.2) * w, y0 - h * a / 100, x0 + (k + 0.8) * w, y0), fill=(70, 120, 190)); d.text((x0 + (k + 0.5) * w, y0 + 20), chr(65 + k), fill="black", font=font(18), anchor="mm")
    k = r.randrange(n); unit = {5: "a multiple of 5", 2: "an even number", 1: "a whole number"}[step]; return [im], f"What is the value of bar {chr(65 + k)} in the chart? Every value is {unit}. Answer with the number only.", str(v[k])
def count(r, l):
    n = r.randrange(*((7, 12), (12, 18), (18, 27))[l - 1]); R = (62, 54, 46)[l - 1]; im, d = canvas(); at = []; dots = [(R * q * math.cos(t), R * q * math.sin(t)) for q in (0.3, 0.6, 0.9) for t in range(12)]
    seen = lambda k, c: sum(all(math.dist((c[k][0] + u, c[k][1] + v), p) > R for p in c[k + 1:]) for u, v in dots) >= len(dots) * 0.3
    while len(at) < n:      # drawn in order, each touching another; about 30% or more of every disc stays in sight
        c = at + [(r.randrange(R, SIDE - R), r.randrange(R, SIDE - R))]
        if (not at or min(math.dist(c[-1], p) for p in at) < 1.7 * R) and all(seen(k, c) for k in range(len(at))): at = c
    for x, y in at: d.ellipse((x - R, y - R, x + R, y + R), fill=(90, 150, 220), outline="black", width=2)
    return [im], "How many discs are in the image? They overlap. Answer with one number only.", str(n)
COLOURS, SHAPES = {"red": (220, 40, 40), "blue": (40, 70, 220), "green": (30, 150, 60), "orange": (245, 150, 20), "purple": (140, 50, 170), "black": (0, 0, 0)}, ("circle", "square", "triangle", "star", "cross")
def shape(d, x, y, s, c, k):
    f = COLOURS[c]
    if k == "circle": d.ellipse((x - s, y - s, x + s, y + s), fill=f)
    elif k == "square": d.rectangle((x - s * 0.9, y - s * 0.9, x + s * 0.9, y + s * 0.9), fill=f)
    elif k == "triangle": d.polygon([(x, y - s), (x + s, y + s * 0.8), (x - s, y + s * 0.8)], fill=f)
    elif k == "star": d.polygon([(x + (s if j % 2 == 0 else s * 0.42) * math.sin(j * math.pi / 5), y - (s if j % 2 == 0 else s * 0.42) * math.cos(j * math.pi / 5)) for j in range(10)], fill=f)
    else: d.rectangle((x - s, y - s * 0.3, x + s, y + s * 0.3), fill=f); d.rectangle((x - s * 0.3, y - s, x + s * 0.3, y + s), fill=f)
def cells(g, side, n):
    im, d = canvas(side); w = side / n
    for y in range(n):
        for x in range(n): shape(d, (x + 0.5) * w, (y + 0.5) * w, w * 0.33, *g[y][x])
    return im
ALL = [(c, k) for c in COLOURS for k in SHAPES]
def spatial(r, l):          # the anchor is the only one of its kind
    n = (4, 6, 8)[l - 1]; a = r.choice(ALL); rest = [p for p in ALL if p != a]; g = [[r.choice(rest) for _ in range(n)] for _ in range(n)]; y, x = r.randrange(n), r.randrange(n); g[y][x] = a
    moves = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if 0 <= y + dy < n and 0 <= x + dx < n and (abs(dy) + abs(dx) == 1 if l == 1 else dy and dx if l == 2 else dy and dx and abs(dy) + abs(dx) >= 3)]
    dy, dx = r.choice(moves); say = lambda k, neg, pos: f"{abs(k)} cell{'s' * (abs(k) > 1)} {neg if k < 0 else pos}"; way = " and ".join(([say(dy, "up", "down")] if dy else []) + ([say(dx, "to the left", "to the right")] if dx else []))
    return [cells(g, SIDE, n)], f"The image is a grid of shapes ({', '.join(SHAPES)}) in six colours ({', '.join(COLOURS)}). Start at the only {a[0]} {a[1]} and go {way}. Which shape is there? Answer with its colour and shape only, such as 'red star'.", " ".join(g[y + dy][x + dx])
def diff(r, l):
    n = (4, 6, 8)[l - 1]; g = [[r.choice(ALL) for _ in range(n)] for _ in range(n)]; y, x = r.randrange(n), r.randrange(n); h = [list(q) for q in g]; c, k = g[y][x]
    h[y][x] = (r.choice([q for q in COLOURS if q != c]), k) if r.random() < 0.5 else (c, r.choice([q for q in SHAPES if q != k]))
    return [cells(g, 546, n), cells(h, 546, n)], f"The two images show the same {n} by {n} grid of shapes, but one cell is different. Which one? Count rows from the top and columns from the left, from 1. Answer with the row and the column only, such as '2,3'.", f"{y + 1},{x + 1}"
NOTE = ("The table above comes from the monthly stock report of a warehouse. Every row is one shelf and every column is one product line. The numbers are counts of boxes, taken by hand on the last working day of the month. Shelves are "
        "numbered from top to bottom and product lines are lettered from left to right. Damaged boxes were removed before the count, and boxes on loan to another site were left out. The report was checked by two people, who agreed on every number. "
        "Prices, weights and delivery dates are kept in a separate file and are not needed here. Nothing in this note changes any number in the table; it only explains where the numbers come from and how the rows and the columns are named. "
        "Please look up a single number for us, and take care to stay in the right row and in the right column. ")
def big(r, l): im, q, a = table(r, l, 1302, ((18, 13), (26, 18), (36, 24))); return im, NOTE + q, a
KINDS = {"read": read, "table": table, "chart": chart, "count": count, "spatial": spatial, "diff": diff}
def make(g, l, i): f = big if g == "big" else KINDS[list(KINDS)[i % 6]] if g == "eight" else KINDS[g]; return f(random.Random(f"visionhard/{g}/{l}/{i}"), l)
def png(im): b = io.BytesIO(); im.save(b, "PNG", compress_level=1); return b.getvalue()
def norm(text):    # forgives case, a final stop, quotes and spaces around a comma, nothing else
    t = re.sub(r"\s*,\s*", ",", text.strip().strip(".*'\"`").strip()).lower(); return re.sub(r"\s+", " ", t)
def ask(job):
    g, l, i = job; d = {"group": g, "level": l, "i": i, "ok": False}
    if time.perf_counter() - start > BUDGET: return {**d, "skipped": True}
    ims, q, want = make(g, l, i); raw = [png(im) for im in ims]; d.update(want=want, sha=hashlib.sha1(b"".join(im.tobytes() for im in ims) + q.encode()).hexdigest())
    parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(p).decode()}} for p in raw] + [{"type": "text", "text": q}]
    b = {"model": "dsv41", "temperature": 0, "max_tokens": 1000 if EFFORT else 48, "messages": [{"role": "user", "content": parts}], "logprobs": True, "top_logprobs": 3, "chat_template_kwargs": {"thinking": True, "reasoning_effort": EFFORT} if EFFORT else {"thinking": False}}
    try:
        with urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), HDR), timeout=60) as f: a = json.load(f)
        c = a["choices"][0]; got = c["message"].get("content") or ""
        return {**d, "ok": norm(got) == want.lower(), "got": got, "finish": c["finish_reason"], "prompt_tokens": a["usage"]["prompt_tokens"], "tokens": [(x["token"], x["logprob"], [(y["token"], y["logprob"]) for y in x.get("top_logprobs") or []]) for x in (c.get("logprobs") or {}).get("content") or []]}
    except Exception as e: return {**d, "error": repr(e) + (" " + e.read().decode(errors="replace")[:200] if hasattr(e, "read") else "")}
if __name__ == "__main__":
    if os.environ.get("DUMP"):      # DUMP=<folder>: write the images of question 0 of every group and level, ask nothing
        for g in [*KINDS, "big"]:
            for l in (1, 2, 3):
                ims, q, a = make(g, l, 0); print(g, l, a, "|", q[-230:])
                for k, im in enumerate(ims): im.save(f"{os.environ['DUMP']}/{g}{l}{'ab'[k] if len(ims) > 1 else ''}.png")
        sys.exit()
    start = time.perf_counter(); R = []; bad = 0
    one = sorted([(g, l, i) for g in KINDS for l in (1, 2, 3) for i in range(N)] + [("big", l, i) for l in (1, 2, 3) for i in range(BIG)], key=lambda j: j[2])     # question 0 of all, then 1: a stop at BUDGET thins all alike
    with ThreadPoolExecutor(1) as ex: R += ex.map(ask, one)
    t1 = time.perf_counter()
    with ThreadPoolExecutor(8) as ex: R += ex.map(ask, [("eight", l, i) for i in range(EIGHT) for l in (1, 2, 3)])
    with open(OUT, "w") as f: f.writelines(json.dumps(d) + "\n" for d in R)
    for g in [*KINDS, "big", "eight"]:
        for l in (1, 2, 3):
            G = [d for d in R if (d["group"], d["level"]) == (g, l)]; V = [d for d in G if "finish" in d]; E = [d["error"] for d in G if "error" in d]; bad += len(E); p = [d["prompt_tokens"] for d in V]
            print(json.dumps({"group": g, "level": l, "n": len(V), "correct": sum(d["ok"] for d in V), "at_limit": sum(d["finish"] == "length" for d in V), "errors": len(E), "skipped": sum("skipped" in d for d in G), "prompt_tokens_min_max": [min(p), max(p)] if p else None, **({"error": E[0][:300]} if E else {})}), flush=True)
    print(json.dumps({"questions": sum("finish" in d for d in R), "correct": sum(d["ok"] for d in R), "one_at_a_time_s": round(t1 - start, 1), "eight_s": round(time.perf_counter() - t1, 1)}), flush=True); sys.exit(bool(bad))
