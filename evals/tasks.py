"""The five tasks. Each takes (client, n, seed, **opts) and returns a list of
per-sample dicts holding only numbers: {"score": float|None, ...metrics}.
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

from .common import DEFAULT_CACHE, fetch_rows, sample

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
    out = []
    for row in rows:
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        msg, usage = client.chat([{"role": "user", "content": row["question"] +
            "\n\nSolve step by step, then end with the final number alone as: #### <number>"}])
        text = msg["content"]
        pred = text.split("####")[-1] if "####" in text else text
        out.append({"score": float(_same_number(last_number(pred), gold)),
                    "completion_tokens": usage.get("completion_tokens")})
    return out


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
    out = []
    for row in rows:
        msg, usage = client.chat([{"role": "user", "content":
            "Complete this Python function. Reply with the complete function in one "
            "```python code block.\n\n" + row["prompt"]}])
        code = extract_code(msg["content"])
        # The prompt supplies imports; the model's definition then overrides its stub.
        src = f"{row['prompt']}\n    pass\n\n{code}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"
        out.append({"score": float(run_program(src, exec_timeout)),
                    "completion_tokens": usage.get("completion_tokens")})
    return out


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


def tools(client, n, seed, **_):
    out = []
    for case in tool_cases(n, seed):
        msg, usage = client.chat([{"role": "user", "content": case["prompt"]}], tools=case["tools"])
        name, args = parse_tool_call(msg)
        out.append({"score": float(name == case["name"] and _args_equal(args, case["args"])),
                    "name_correct": float(name == case["name"]),
                    "completion_tokens": usage.get("completion_tokens")})
    return out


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
    out = []
    for length in lengths:
        for i in range(n):
            prompt, code = needle_case(length, (i + 0.5) / n, seed * 1000 + i)
            msg, usage = client.chat([{"role": "user", "content": prompt}], max_tokens=256)
            out.append({"score": float(code in msg["content"].replace(",", "")),
                        "context_tokens_target": length, "prompt_tokens": usage.get("prompt_tokens")})
    return out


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
    out = []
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
        out.append(rec)
    return out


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


TASKS = {"gsm8k": gsm8k, "humaneval": humaneval, "tools": tools, "needle": needle, "ppl": perplexity}
PROPORTION = {"gsm8k", "humaneval", "tools", "needle"}
