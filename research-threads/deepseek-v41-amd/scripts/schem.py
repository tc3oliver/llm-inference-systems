"""Reading circuit diagrams, inside the server container. Sheets are generated: A3 landscape at 300 dpi, 96 two-terminal parts with
reference, value and net label in 1.8 mm text (net labels slightly smaller), and wires between rows that may cross. Questions: value of a part, net label of a part,
and which part a wire leads to. The same questions go out with the sheet prepared in different ways. JSON lines, no model text.
A sheet is resized to fit 1024 image tokens (cells of 42 px), about 1550 x 1090 px at this shape; tiles avoid that loss."""
import base64, io, json, os, random, re, statistics as st, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["VLLM_API_KEY"]}
W, H, C, R = 4961, 3508, 12, 8
F = ImageFont.load_default(size=30)          # about 21 px capitals: 1.8 mm at 300 dpi
def sheet(seed):
    r = random.Random(seed); im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); L = dict(fill="black", width=3)
    d.rectangle((40, 40, W - 40, H - 40), outline="black", width=4); refs = r.sample(range(1, 400), C * R); nets = r.sample(range(100, 999), C * R)
    parts = []
    for i in range(C * R):
        c, w = i % C, i // C; x, y = 130 + c * 395, 200 + w * 415; k = r.choice("RCL")
        v = {"R": r.choice(["{}k", "{}R", "{}M"]), "C": r.choice(["{}nF", "{}pF", "{}uF"]), "L": "{}uH"}[k].format(r.choice([10, 12, 15, 18, 22, 27, 33, 39, 47, 56, 68, 82, 4.7, 2.2, 3.3, 6.8]))
        n = r.choice(["SDA", "SCL", "VDD", "RST", "CLK", "GPIO", "ADC", "PWM"]) + f"_{nets[i]}"
        d.line((x, y, x + 60, y), **L); d.line((x + 180, y, x + 240, y), **L)
        if k == "R": d.rectangle((x + 60, y - 18, x + 180, y + 18), outline="black", width=3)
        elif k == "C": d.line((x + 60, y, x + 110, y), **L); d.line((x + 130, y, x + 180, y), **L); d.line((x + 110, y - 30, x + 110, y + 30), **L); d.line((x + 130, y - 30, x + 130, y + 30), **L)
        else: [d.arc((x + 60 + 30 * j, y - 15, x + 90 + 30 * j, y + 15), 180, 360, fill="black", width=3) for j in range(4)]
        d.text((x + 70, y - 72), f"{k}{refs[i]}", fill="black", font=F); d.text((x + 70, y + 34), v, fill="black", font=F); d.text((x - 60, y - 40), n, fill="black", font=ImageFont.load_default(size=26))
        parts.append({"ref": f"{k}{refs[i]}", "value": v, "net": n, "x": x, "y": y, "to": None})
    for w in range(R - 1):                    # right end of a part down to the left end of a part in the next row
        for j, (a, b) in enumerate(zip(r.sample(range(C), 4), r.sample(range(C), 4))):
            p, q = parts[w * C + a], parts[(w + 1) * C + b]; h = p["y"] + 130 + 40 * j; x1, x2 = p["x"] + 240, q["x"] - 70
            d.line((x1, p["y"], x1, h), **L); d.line((x1, h, x2, h), **L); d.line((x2, h, x2, q["y"]), **L); d.line((x2, q["y"], q["x"], q["y"]), **L); p["to"] = q["ref"]
    return im, parts, r
def url(im): b = io.BytesIO(); im.save(b, "PNG"); return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}
T = lambda s: {"type": "text", "text": s}
def tiles(im, dpi, nx, ny, over=0.12):        # overview first, then overlapping tiles, each with its place in words
    im2 = im.resize((W * dpi // 300, H * dpi // 300), Image.LANCZOS) if dpi != 300 else im; w, h = im2.size; tw, th = w / (nx - (nx - 1) * over), h / (ny - (ny - 1) * over)
    out = [T("The whole sheet:"), url(im)]
    for j in range(ny):
        for i in range(nx): x, y = i * tw * (1 - over), j * th * (1 - over); out += [T(f"Enlarged tile, row {j + 1} of {ny}, column {i + 1} of {nx} (tiles overlap):"), url(im2.crop((int(x), int(y), int(min(w, x + tw)), int(min(h, y + th)))))]
    return out
MODES = {"page 100 dpi": lambda im: [url(im.resize((W // 3, H // 3), Image.LANCZOS))], "page 300 dpi": lambda im: [url(im)],
         "tiles 2x2": lambda im: tiles(im, 200, 2, 2), "tiles 3x3": lambda im: tiles(im, 300, 3, 3), "tiles 4x4": lambda im: tiles(im, 300, 4, 4)}
def ask(parts):
    b = {"model": "dsv41", "temperature": 0, "max_tokens": 8192, "stream": True, "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": parts}]}
    t0 = time.perf_counter(); first = None; txt = ""; p = n = 0; fin = None
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(b).encode(), HDR), timeout=900) as f:
        for l in f:
            if not l.startswith(b"data: {"): continue
            d = json.loads(l[6:])
            for c in d.get("choices", []):
                q = c["delta"]; t = q.get("content") or ""; txt += t; fin = c.get("finish_reason") or fin
                if first is None and (t or q.get("reasoning") or q.get("reasoning_content")): first = time.perf_counter()
            if d.get("usage"): p, n = d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"]
    return {"text": txt, "ttft": first - t0, "s": time.perf_counter() - t0, "prompt": p, "out": n, "finish": fin}
norm = lambda s: re.sub(r"[^A-Z0-9_.]", "", s.upper().replace("Ω", "R").replace("Μ", "U").replace("µ".upper(), "U"))
def questions(seed):
    im, parts, r = sheet(seed); a, b = r.sample(parts, 2); c = r.choice([p for p in parts if p["to"]])
    return im, [("value", f"What is the value printed below {a['ref']}? Answer with the value only.", a["value"]), ("net", f"Which net label is at the left end of {b['ref']}? Answer with the label only.", b["net"]),
        ("wire", f"A wire leaves the right end of {c['ref']} and leads down to the left end of a part in the next row. Wires that cross are not connected. Which part is it? Answer with its reference only.", c["to"])]
if __name__ == "__main__":
    S = [questions(s) for s in range(70, 70 + int(os.environ.get("SHEETS", "16")))]
    for mode, f in MODES.items():
        if os.environ.get("ONLY") and os.environ["ONLY"] not in mode: continue
        P = [f(im) for im, _ in S]; jobs = [(k, q, a, P[i]) for i, (_, Q) in enumerate(S) for k, q, a in Q]
        with ThreadPoolExecutor(4) as ex: O = list(ex.map(lambda j: ask(j[3] + [T(j[1])]), jobs))
        ok = {k: sum(norm(o["text"]) == norm(a) for (kk, _, a, _), o in zip(jobs, O) if kk == k) for k in ("value", "net", "wire")}
        print(json.dumps({"mode": mode, "sheets": len(S), "correct": ok, "at_limit": sum(o["finish"] == "length" for o in O), "images": sum(x["type"] == "image_url" for x in P[0]), "prompt_tokens": O[0]["prompt"],
            "first_question_ttft_s_p50": round(st.median(O[i]["ttft"] for i in range(0, len(O), 3)), 2), "seconds_p50": round(st.median(o["s"] for o in O), 2), "output_tokens_p50": st.median(o["out"] for o in O)}), flush=True)
