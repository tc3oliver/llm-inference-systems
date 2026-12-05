"""Image token budget vs vision score and TTFT, against one running server.

Each case of the evals `vision` task is rendered at 448 px, resized to every requested side, and sent as a streamed
request; sides are interleaved per case (rotated) so the arms are matched in time. Writes one row per request:
side, kind, correct, prompt_tokens, ttft_s, total_s. Model text is not stored.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time

import httpx

import random

from evals.tasks import _COLORS, VISION_KINDS, _shape, vision_case, vision_correct
from harness.server import PeakSampler, wired_plus_compressor_gb

PATCH, MERGE, MIN_PIXELS = 16, 2, 65536  # preprocessor_config.json of the checkpoint


def expected_tokens(side: int) -> int:
    """Image tokens for a square image: pixels are rounded to multiples of patch*merge, floored at min pixels."""
    unit = PATCH * MERGE
    s = max(round(side / unit) * unit, unit)
    while s * s < MIN_PIXELS:
        s += unit
    return (s // unit) ** 2


def resized_png(png: bytes, side: int) -> bytes:
    from PIL import Image

    img = Image.open(io.BytesIO(png))
    if side != img.width:
        img = img.resize((side, side), Image.LANCZOS if side < img.width else Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def native_case(i: int, seed: int, side: int) -> tuple[bytes, str, str, str]:
    """The `vision_case` content drawn directly at `side` px, every length scaled by side/448, nothing resized.

    The random draws are in the same order as `evals.tasks.vision_case`, so at side 448 the PNG bytes are identical.
    """
    from PIL import Image, ImageDraw, ImageFont

    f = side / 448
    sc = lambda v: round(v * f)  # noqa: E731
    rng = random.Random(seed * 100003 + i)
    kind = VISION_KINDS[i % 3]
    img = Image.new("RGB", (side, side), "white")
    d = ImageDraw.Draw(img)
    if kind == "count":
        target = rng.choice(["red", "green", "blue", "yellow"])
        count = rng.randint(1, 9)
        others = [c for c in _COLORS if c != target]
        cells = rng.sample(range(16), count + rng.randint(0, 16 - count - 1))
        for j, cell in enumerate(cells):
            x, y = 16 + (cell % 4) * 108, 16 + (cell // 4) * 108
            colour = target if j < count else rng.choice(others)
            _shape(d, rng.choice(["circle", "square", "triangle"]), (sc(x), sc(y), sc(x + 84), sc(y + 84)), _COLORS[colour])
        q, ans = f"How many {target} shapes are in the image? Answer with a single digit.", str(count)
    elif kind == "number":
        ans = str(rng.randint(10 ** rng.randint(3, 5), 10 ** 6 - 1))[: rng.randint(4, 6)]
        d.text((sc(224), sc(224)), ans, fill="black", font=ImageFont.load_default(size=sc(88)), anchor="mm")
        q = "What number is written in the image? Answer with the digits only."
    else:
        ans = rng.choice(list(_COLORS))
        _shape(d, rng.choice(["circle", "square", "triangle"]), (sc(104), sc(104), sc(344), sc(344)), _COLORS[ans])
        q = "What colour is the shape in the image? Answer with one word: red, green, blue, yellow or black."
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue(), q, ans, kind


def rotated(sides: list[int], i: int) -> list[int]:
    k = i % len(sides)
    return sides[k:] + sides[:k]


def one(http: httpx.Client, model: str, png: bytes, question: str, seed: int) -> tuple[str, float, float, int | None]:
    uri = "data:image/png;base64," + base64.b64encode(png).decode()
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "temperature": 0, "seed": seed,
            "max_tokens": 256, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                                      {"type": "text", "text": question}]}]}
    t0, ttft, text, ptok = time.perf_counter(), None, "", None
    with http.stream("POST", "/chat/completions", json=body) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                ptok = d["usage"].get("prompt_tokens")
            for c in d.get("choices") or []:
                delta = c.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece and ttft is None:
                    ttft = time.perf_counter() - t0
                text += delta.get("content") or ""
    return text, ttft if ttft is not None else float("nan"), time.perf_counter() - t0, ptok


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--api-key")
    p.add_argument("--sides", default="448,320,256")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--native-kind", choices=VISION_KINDS,
                   help="draw only this kind, directly at each side (no resize); n counts cases of that kind")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    sides = [int(s) for s in a.sides.split(",")]
    http = httpx.Client(base_url=a.base_url.rstrip("/"), timeout=600,
                        headers={"Authorization": f"Bearer {a.api_key}"} if a.api_key else {})
    def make(i, s):  # (png, question, answer, kind) for case i at side s
        if a.native_kind:
            return native_case(i, a.seed, s)
        png, q, ans, kind = vision_case(i, a.seed)
        return resized_png(png, s), q, ans, kind

    kidx = VISION_KINDS.index(a.native_kind) if a.native_kind else 0
    step = 3 if a.native_kind else 1
    for w in range(a.warmup):  # warmup cases use indices outside the scored range
        for s in sides:
            png, q, _, _ = make(10_000 * 3 + kidx + step * w, s)
            one(http, a.model, png, q, a.seed)
    with open(a.out, "w") as f, PeakSampler(wired_plus_compressor_gb) as mem:
        for j in range(a.n):
            i = kidx + step * j
            for s in rotated(sides, j):
                png, q, ans, kind = make(i, s)
                text, ttft, total, ptok = one(http, a.model, png, q, a.seed)
                f.write(json.dumps({"i": i, "side": s, "kind": kind, "correct": vision_correct(kind, ans, text),
                                    "native": bool(a.native_kind), "prompt_tokens": ptok, "expected_image_tokens": expected_tokens(s),
                                    "ttft_s": ttft, "total_s": total}) + "\n")
                f.flush()
        f.write(json.dumps({"summary": True, "peak_wired_plus_compressor_gb": mem.peak}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
