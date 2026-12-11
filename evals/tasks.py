"""The tasks. Each takes (client, n, seed, **opts) and yields
per-sample dicts as they complete holding only numbers: {"score": float|None, ...metrics}.
Prompt and completion text stay in memory and are dropped."""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

from .common import DEFAULT_CACHE, fetch_rows, in_shard, sample

# --- GSM8K ------------------------------------------------------------------

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def last_number(text: str) -> str | None:
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    found = _NUM.findall(boxed[-1]) if boxed else _NUM.findall(text)
    if not found:
        return None
    return found[-1].replace(",", "").rstrip(".")


def _same_number(a: str | None, b: str) -> bool:
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def gsm8k(client, n, seed, cache=DEFAULT_CACHE, **_):
    rows = sample(fetch_rows("openai/gsm8k", "main", "test", cache), n, seed)
    for row in rows:
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        msg, usage = client.chat([{"role": "user", "content": row["question"] +
            "\n\nSolve step by step, then end with the final number alone as: #### <number>"}])
        text = msg["content"]
        pred = text.split("####")[-1] if "####" in text else text
        yield ({"score": float(_same_number(last_number(pred), gold)),
                    "completion_tokens": usage.get("completion_tokens")})


# --- HumanEval+ -------------------------------------------------------------

def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text, flags=re.DOTALL)
    return max(blocks, key=len) if blocks else text


def run_program(src: str, timeout: float) -> bool:
    """Run untrusted model code in a subprocess. Isolation is a timeout, a
    throwaway cwd and `-I`; it is not a sandbox. shortcut: run inside a
    container when the endpoint under test is not trusted."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prog.py"
        path.write_text(src)
        try:
            r = subprocess.run([sys.executable, "-I", str(path)], check=False, cwd=tmp, timeout=timeout,
                               capture_output=True)
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0


def humaneval(client, n, seed, cache=DEFAULT_CACHE, exec_timeout=30.0, **_):
    rows = sample(fetch_rows("evalplus/humanevalplus", "default", "test", cache), n, seed)
    for row in rows:
        msg, usage = client.chat([{"role": "user", "content":
            "Complete this Python function. Reply with the complete function in one "
            "```python code block.\n\n" + row["prompt"]}])
        code = extract_code(msg["content"])
        # The prompt supplies imports; the model's definition then overrides its stub.
        src = f"{row['prompt']}\n    pass\n\n{code}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"
        yield ({"score": float(run_program(src, exec_timeout)),
                    "completion_tokens": usage.get("completion_tokens"), "task_id": row.get("task_id")})


# --- Tool calling -----------------------------------------------------------

# Generated from a seed; names and shapes are ours, not copied from a benchmark.
_TOOLS = {
    "convert_units": {"description": "Convert a quantity between units.",
                      "props": {"value": "number", "from_unit": "string", "to_unit": "string"}},
    "book_room": {"description": "Reserve a meeting room.",
                  "props": {"room": "string", "attendees": "integer", "day": "string"}},
    "set_thermostat": {"description": "Set a target temperature.",
                       "props": {"zone": "string", "celsius": "number"}},
    "send_invoice": {"description": "Send an invoice to a customer.",
                     "props": {"customer": "string", "amount": "number", "currency": "string"}},
    "search_inventory": {"description": "Look up stock for an item.",
                         "props": {"sku": "string", "warehouse": "string"}},
    "schedule_backup": {"description": "Schedule a backup job.",
                        "props": {"target": "string", "hour": "integer"}},
}
_WORDS = ["alder", "birch", "cobalt", "delta", "ember", "fjord", "garnet", "harbor",
          "indigo", "juniper", "kestrel", "lumen"]


def _value(rng, typ):
    if typ == "integer":
        return rng.randint(2, 90)
    if typ == "number":
        return round(rng.uniform(1, 500), 1)
    return rng.choice(_WORDS)


def tool_cases(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    cases = []
    for _ in range(n):
        names = rng.sample(sorted(_TOOLS), 3)
        target = rng.choice(names)
        args = {k: _value(rng, t) for k, t in _TOOLS[target]["props"].items()}
        ask = ", ".join(f"{k.replace('_', ' ')} = {v}" for k, v in args.items())
        cases.append({"tools": [spec(nm) for nm in names], "name": target, "args": args,
                      "prompt": f"Please call the right tool for this request with {ask}."})
    return cases


def spec(name: str) -> dict:
    t = _TOOLS[name]
    return {"type": "function", "function": {
        "name": name, "description": t["description"],
        "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in t["props"].items()},
                       "required": list(t["props"])}}}


def parse_tool_call(msg: dict) -> tuple[str | None, dict | None]:
    calls = msg.get("tool_calls") or []
    if calls:
        fn = calls[0].get("function") or {}
        raw = fn.get("arguments")
        try:
            return fn.get("name"), json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            return fn.get("name"), None
    # Fallback for servers that leave the Qwen-style tag in the content.
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", msg.get("content") or "", re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            return obj.get("name"), obj.get("arguments")
        except json.JSONDecodeError:
            pass
    return None, None


def _args_equal(got, want) -> bool:
    if not isinstance(got, dict) or got.keys() != want.keys():
        return False
    return all(got[k] == want[k] or (isinstance(want[k], (int, float)) and isinstance(got[k], (int, float))
                                     and not isinstance(got[k], bool) and math.isclose(got[k], want[k]))
               for k in want)


def _tool_chat(client, messages, tools, **kw):
    """client.chat that returns None when oMLX answers 500 for a tool call it cannot parse.

    That is a failed sample, not a dead run; any other HTTP error is raised.
    """
    try:
        return client.chat(messages, tools=tools, **kw)
    except httpx.HTTPStatusError as e:
        if e.response.status_code != 500 or "unrecoverable tool call" not in e.response.text:
            raise
        return None


def tools(client, n, seed, **_):
    for case in tool_cases(n, seed):
        res = _tool_chat(client, [{"role": "user", "content": case["prompt"]}], case["tools"])
        if res is None:
            yield {"score": 0.0, "name_correct": 0.0, "completion_tokens": None, "malformed_tool_call": 1.0}
            continue
        msg, usage = res
        name, args = parse_tool_call(msg)
        yield ({"score": float(name == case["name"] and _args_equal(args, case["args"])),
                    "name_correct": float(name == case["name"]),
                    "completion_tokens": usage.get("completion_tokens")})


# --- Needle retrieval -------------------------------------------------------

def needle_case(target_tokens: int, depth: float, seed: int) -> tuple[str, str]:
    """Filler of seeded words at ~4 chars/token, one needle at `depth` (0..1)."""
    rng = random.Random(seed)
    code = str(rng.randint(10000, 99999))
    sentences, chars = [], 0
    while chars < target_tokens * 4:
        s = " ".join(rng.choice(_WORDS) + str(rng.randint(0, 99)) for _ in range(12)) + "."
        sentences.append(s)
        chars += len(s) + 1
    sentences.insert(int(len(sentences) * depth), f"The vault access code is {code}.")
    return " ".join(sentences) + "\n\nWhat is the vault access code? Answer with the number only.", code


def needle(client, n, seed, lengths=(8192,), **_):
    for length in lengths:
        for i in range(n):
            if not in_shard(i):
                continue
            prompt, code = needle_case(length, (i + 0.5) / n, seed * 1000 + i)
            msg, usage = client.chat([{"role": "user", "content": prompt}], max_tokens=256)
            yield ({"score": float(code in msg["content"].replace(",", "")),
                        "context_tokens_target": length, "prompt_tokens": usage.get("prompt_tokens")})


# --- Long-context multi-turn tool use ---------------------------------------

TOOLS_LONG_TURNS = 4


def tools_long_case(target_tokens: int, seed: int, turns: int = TOOLS_LONG_TURNS) -> dict:
    """Seeded filler plus `turns` sequential tool requests over the same three tools."""
    filler, _ = needle_case(target_tokens, 0.5, seed)
    filler = filler.rsplit("\n\n", 1)[0]  # drop the needle question; the filler is only context
    offered = tool_cases(1, seed)[0]["tools"]
    rng = random.Random(seed)
    steps = []
    for _ in range(turns):
        target = rng.choice([t["function"]["name"] for t in offered])
        args = {k: _value(rng, t) for k, t in _TOOLS[target]["props"].items()}
        ask = ", ".join(f"{k.replace('_', ' ')} = {v}" for k, v in args.items())
        steps.append({"name": target, "args": args,
                      "prompt": f"Please call the right tool for this request with {ask}."})
    return {"filler": filler, "tools": offered, "steps": steps}


def tools_long(client, n, seed, lengths=(32768,), **_):
    """Score each turn on its own: the history carries the correct earlier calls (teacher-forced)."""
    for i in range(n):
        if not in_shard(i):
            continue
        case = tools_long_case(lengths[-1], seed * 1000 + i)
        msgs = []
        for t, st in enumerate(case["steps"]):
            text = st["prompt"] if t else case["filler"] + "\n\n" + st["prompt"]
            msgs.append({"role": "user", "content": text})
            res = _tool_chat(client, msgs, case["tools"], max_tokens=256)
            if res is None:
                yield {"score": 0.0, "name_correct": 0.0, "parsed": 0.0, "case": i, "turn": t,
                       "prompt_tokens": None, "completion_tokens": None, "malformed_tool_call": 1.0}
            else:
                msg, usage = res
                name, args = parse_tool_call(msg)
                yield {"score": float(name == st["name"] and _args_equal(args, st["args"])),
                       "name_correct": float(name == st["name"]), "parsed": float(name is not None),
                       "case": i, "turn": t, "prompt_tokens": usage.get("prompt_tokens"),
                       "completion_tokens": usage.get("completion_tokens")}
            cid = f"call_{i}_{t}"
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{
                "id": cid, "type": "function",
                "function": {"name": st["name"], "arguments": json.dumps(st["args"])}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps({"status": "ok", "ref": t})})


# --- Vision (synthetic images) ----------------------------------------------

_COLORS = {"red": (220, 30, 30), "green": (30, 160, 60), "blue": (40, 80, 220),
           "yellow": (245, 215, 30), "black": (10, 10, 10)}
_NUMWORDS = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"])}
VISION_KINDS = ("count", "number", "colour")


def _shape(draw, kind, box, fill):
    x0, y0, x1, y1 = box
    if kind == "circle":
        draw.ellipse(box, fill=fill)
    elif kind == "square":
        draw.rectangle(box, fill=fill)
    else:
        draw.polygon([((x0 + x1) / 2, y0), (x1, y1), (x0, y1)], fill=fill)


def vision_case(i: int, seed: int) -> tuple[bytes, str, str, str]:
    """(png bytes, question, expected answer, kind). Kind cycles with i so n is split evenly."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    rng = random.Random(seed * 100003 + i)
    kind = VISION_KINDS[i % 3]
    img = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(img)
    if kind == "count":
        target = rng.choice(["red", "green", "blue", "yellow"])
        count = rng.randint(1, 9)
        others = [c for c in _COLORS if c != target]
        cells = rng.sample(range(16), count + rng.randint(0, 16 - count - 1))
        for j, cell in enumerate(cells):
            x, y = 16 + (cell % 4) * 108, 16 + (cell // 4) * 108
            colour = target if j < count else rng.choice(others)
            _shape(d, rng.choice(["circle", "square", "triangle"]), (x, y, x + 84, y + 84), _COLORS[colour])
        q, ans = f"How many {target} shapes are in the image? Answer with a single digit.", str(count)
    elif kind == "number":
        ans = str(rng.randint(10 ** rng.randint(3, 5), 10 ** 6 - 1))[: rng.randint(4, 6)]
        font = ImageFont.load_default(size=88)
        d.text((224, 224), ans, fill="black", font=font, anchor="mm")
        q = "What number is written in the image? Answer with the digits only."
    else:
        ans = rng.choice(list(_COLORS))
        _shape(d, rng.choice(["circle", "square", "triangle"]), (104, 104, 344, 344), _COLORS[ans])
        q = "What colour is the shape in the image? Answer with one word: red, green, blue, yellow or black."
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue(), q, ans, kind


def vision_correct(kind: str, ans: str, text: str) -> bool:
    t = text.lower()
    if kind == "number":
        return re.sub(r"[\s,]", "", t).strip(". ") == ans or ans in re.findall(r"\d+", re.sub(r"(?<=\d)[ ,](?=\d)", "", t))
    if kind == "colour":
        return {c for c in _COLORS if re.search(rf"\b{c}\b", t)} == {ans}
    found = re.findall(r"\b(?:[1-9]|" + "|".join(w for w in _NUMWORDS if w != "zero") + r")\b", t)
    return bool(found) and str(_NUMWORDS.get(found[-1], found[-1])) == ans


def vision(client, n, seed, **_):
    import base64

    for i in range(n):
        png, question, ans, kind = vision_case(i, seed)
        uri = "data:image/png;base64," + base64.b64encode(png).decode()
        msg, usage = client.chat([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": question}]}],
            max_tokens=256)
        yield {"score": float(vision_correct(kind, ans, msg["content"])), "kind": kind,
               "prompt_tokens": usage.get("prompt_tokens")}


# --- Perplexity and KLD -----------------------------------------------------

def _chunks(rows: list[dict], n: int, chars: int, seed: int) -> list[str]:
    text = "".join(r["text"] for r in rows)
    starts = sorted(random.Random(seed).sample(range(max(1, len(text) - chars)), n))
    return [text[s:s + chars] for s in starts]


def _echo(client, text: str, top_k: int) -> dict:
    data = client.complete(text, max_tokens=1, echo=True, logprobs=top_k, temperature=0)
    lp = data["choices"][0].get("logprobs")
    if not lp or not lp.get("token_logprobs"):
        raise RuntimeError("endpoint did not return echoed logprobs; use the in-process path")
    return lp


def kld_inprocess(*_a, **_k):
    """STUB: full-vocabulary KLD with mlx-lm / mlx-vlm in the same process.
    Not implemented. The endpoint path below only sees top-k logprobs, so its KLD is
    truncated to the reference's top-k support and is a lower bound on the true KLD."""
    raise NotImplementedError("in-process mlx path is a stub")


def perplexity(client, n, seed, cache=DEFAULT_CACHE, ctx_tokens=512, top_k=20, ref_dir=None, **_):
    """Perplexity per chunk. With `ref_dir`, the first run stores the top-k logprobs of
    the reference there; later runs also report truncated KLD(ref || this)."""
    rows = fetch_rows("Salesforce/wikitext", "wikitext-2-raw-v1", "test", cache)
    for i, chunk in enumerate(_chunks(rows, n, ctx_tokens * 4, seed)):
        lp = _echo(client, chunk, top_k)
        tl = lp["token_logprobs"][1:]
        rec = {"score": math.exp(-sum(tl) / len(tl)), "tokens": len(tl), "kld": None}
        if ref_dir:
            ref_path = Path(ref_dir) / f"ref-seed{seed}-k{top_k}-{ctx_tokens}-{i}.json"
            top = [t or {} for t in lp["top_logprobs"][1:]]
            if not ref_path.exists():
                ref_path.parent.mkdir(parents=True, exist_ok=True)
                ref_path.write_text(json.dumps(top))
            else:
                ref = json.loads(ref_path.read_text())
                if len(ref) == len(top):
                    rec["kld"] = truncated_kld(ref, top)
        yield (rec)


def truncated_kld(ref: list[dict], cand: list[dict]) -> float:
    """Mean over positions of sum_t P(t) (log P(t) - log Q(t)) on the reference's top-k
    tokens, both renormalized over them. A token missing from the candidate's top-k gets
    that position's smallest candidate logprob (so the term is understated)."""
    total = 0.0
    for r, c in zip(ref, cand):
        if not r:
            continue
        floor = min(c.values()) if c else -30.0
        q = {t: c.get(t, floor) for t in r}
        zp = math.log(sum(math.exp(v) for v in r.values()))
        zq = math.log(sum(math.exp(v) for v in q.values()))
        total += sum(math.exp(v - zp) * ((v - zp) - (q[t] - zq)) for t, v in r.items())
    return total / max(1, len(ref))


# --- Traditional Chinese, vision multiple choice, harder maths (final-candidate quality suite) -----------

# Taiwanese exam subjects of TMMLU+ (MIT); each has a `test` split with question, A-D, answer.
TMMLU_SUBJECTS = ("accounting", "administrative_law", "basic_medical_science", "chinese_language_and_literature",
                  "computer_science", "economics", "geography_of_taiwan", "junior_math_exam", "logic_reasoning",
                  "pharmacology", "physics", "politic_science", "taxation", "three_principles_of_people",
                  "trade", "tve_chinese_language")
# Characters that exist only in Simplified Chinese; one of them in a Traditional-Chinese reply marks a script slip.
_SIMPLIFIED_ONLY = set("这个们对说时点还没么来为发过从让两开长门问间东车见边头体气实现经学应当关将进动种国与产处")


def choice_letter(text: str) -> str | None:
    """The answer letter A-D: an explicit 答案/answer marker if present, else the last standalone letter."""
    m = re.findall(r"(?:答案|answer)\s*(?:是|為|为|:|：)?\s*[\(（「]?([ABCD])\b", text, re.IGNORECASE)
    if m:
        return m[-1].upper()
    m = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", text)
    return m[-1] if m else None


def tmmlu(client, n, seed, cache=DEFAULT_CACHE, **_):
    """Traditional Chinese multiple choice. The reply is asked to give a one-sentence reason in Traditional
    Chinese first, so `script_ok` (no Simplified-only character) is measured on free text too."""
    pool = []
    for sub in TMMLU_SUBJECTS:
        pool += [{**r, "_subject": sub} for r in fetch_rows("ikala/tmmluplus", sub, "test", cache)]
    for row in sample(pool, n, seed):
        q = f"{row['question']}\nA. {row['A']}\nB. {row['B']}\nC. {row['C']}\nD. {row['D']}"
        msg, usage = client.chat([{"role": "user", "content":
            "以下是單選題。請先用一句繁體中文說明理由，最後一行以「答案：X」作結（X 為 A、B、C 或 D）。\n\n" + q}])
        text = msg["content"]
        yield {"score": float(choice_letter(text) == str(row["answer"]).strip().upper()),
               "script_ok": float(not (set(text) & _SIMPLIFIED_ONLY)), "subject": row["_subject"],
               "completion_tokens": usage.get("completion_tokens")}


def _mmmu_image(row, cache=DEFAULT_CACHE) -> bytes:
    """The row's image, kept in the rows cache after the first download so every build sees the same bytes. The
    datasets-server image links are signed and expire and the rows API rate-limits bursts: when the download is not an
    image, wait and fetch the row again for a fresh link."""
    import time
    from pathlib import Path

    path = Path(cache) / f"mmmu-{row['_cfg']}-{row['_idx']}.img"
    if path.exists():
        return path.read_bytes()
    src = row["image_1"]["src"]
    for wait in (0, 5, 15, 30, 60, 90):
        time.sleep(wait)
        r = httpx.get(src, timeout=60, follow_redirects=True)
        if r.status_code == 200 and (r.content[:4] in (b"\x89PNG", b"GIF8", b"RIFF") or r.content[:3] == b"\xff\xd8\xff"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
            return r.content
        fresh = httpx.get("https://datasets-server.huggingface.co/rows", timeout=60, params={
            "dataset": "MMMU/MMMU", "config": row["_cfg"], "split": "validation", "offset": row["_idx"], "length": 1})
        if fresh.status_code == 200:
            src = fresh.json()["rows"][0]["row"]["image_1"]["src"]
    raise RuntimeError("MMMU image could not be fetched")


def mmmu(client, n, seed, cache=DEFAULT_CACHE, **_):
    """MMMU validation, single-image multiple-choice questions (dataset card: Apache-2.0). Images are fetched at run
    time; nothing is stored. Seeded sample, so two builds see the same questions."""
    import ast
    import base64

    import time

    for wait in (0, 5, 15, 30, 60):
        time.sleep(wait)
        r = httpx.get("https://datasets-server.huggingface.co/splits", params={"dataset": "MMMU/MMMU"}, timeout=60)
        if r.status_code == 200:
            break
    cfgs = r.raise_for_status().json()["splits"]
    pool = []
    for c in sorted({x["config"] for x in cfgs}):
        pool += [{**r, "_cfg": c, "_idx": i} for i, r in enumerate(fetch_rows("MMMU/MMMU", c, "validation", cache))
                 if r.get("question_type") == "multiple-choice" and r.get("image_1") and not r.get("image_2")]
    for row in sample(pool, n, seed):
        opts = ast.literal_eval(row["options"])
        q = re.sub(r"<image \d+>", "the image", row["question"]) + "\n" + "\n".join(
            f"{'ABCDEFGHIJ'[i]}. {o}" for i, o in enumerate(opts)) + "\nAnswer with the option letter only."
        img = _mmmu_image(row, cache)
        uri = "data:image/png;base64," + base64.b64encode(img).decode()
        msg, usage = client.chat([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": q}]}], max_tokens=512)
        m = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", msg["content"])
        yield {"score": float(bool(m) and m[0] == str(row["answer"]).strip().upper()),
               "subject": row.get("subfield") or row.get("id", "").rsplit("_", 1)[0],
               "prompt_tokens": usage.get("prompt_tokens")}


def boxed(text: str) -> str | None:
    """Contents of the last \\boxed{...}, braces balanced."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7 : j - 1] if depth == 0 else None


def _norm_answer(a: str) -> str:
    a = re.sub(r"\\(?:left|right|!|,|;|text\{[^}]*\})|\s|\$|\^\{?\\circ\}?", "", a.replace("dfrac", "frac").replace("tfrac", "frac"))
    return a.rstrip(".")


def math_equal(got: str | None, want: str) -> bool:
    if got is None:
        return False
    g, w = _norm_answer(got), _norm_answer(want)
    if g == w:
        return True
    try:
        return abs(float(g.replace(",", "")) - float(w.replace(",", ""))) < 1e-9
    except ValueError:
        return False


def math500(client, n, seed, cache=DEFAULT_CACHE, **_):
    """MATH-500 problems of level 3-5 (thinking on is the point; a truncated reasoning trace scores 0)."""
    rows = [r for r in fetch_rows("HuggingFaceH4/MATH-500", "default", "test", cache) if int(r["level"]) >= 3]
    for row in sample(rows, n, seed):
        msg, usage = client.chat([{"role": "user", "content":
            row["problem"] + "\n\nPut the final answer in \\boxed{}."}])
        yield {"score": float(math_equal(boxed(msg["content"]), row["answer"])), "level": int(row["level"]),
               "completion_tokens": usage.get("completion_tokens"),
               "truncated": float(usage.get("completion_tokens") == client.max_tokens)}


TASKS = {"gsm8k": gsm8k, "humaneval": humaneval, "tools": tools, "needle": needle, "tools_long": tools_long, "vision": vision, "ppl": perplexity,
         "tmmlu": tmmlu, "mmmu": mmmu, "math500": math500}
PROPORTION = {"gsm8k", "humaneval", "tools", "needle", "tools_long", "vision", "tmmlu", "mmmu", "math500"}
