"""Deterministic evaluation text: seeded synthetic categories plus a public slice.

Synthetic text is generated, never captured (DATA_POLICY). The public slice is
fetched at run time and is never written to disk; only token ids are cached.
"""

import json
import random
import time

CATEGORIES = ("code", "tool_json", "prose", "wikitext")

_WORDS = (
    "system cache window token model layer memory request latency batch "
    "prefix draft decode kernel stream shard expert router margin budget "
    "signal sample window result cost metric table vector queue worker"
).split()
_FUNCS = ("fetch", "merge", "split", "score", "load", "scan", "reduce", "pack")
_TOOLS = ("search_files", "read_file", "run_tests", "edit_file", "list_dir")
_WIKI_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=Salesforce/wikitext"
    "&config=wikitext-2-raw-v1&split={split}&length=100&offset="
)


def _code(r: random.Random) -> str:
    out = []
    for _ in range(40):
        f, a, b = r.choice(_FUNCS), r.choice(_WORDS), r.choice(_WORDS)
        n = r.randint(2, 99)
        out.append(
            f"def {f}_{a}(items, {b}={n}):\n"
            f"    out = []\n    for i, x in enumerate(items):\n"
            f"        if x.{a} > {b} * {r.randint(1, 9)}:\n"
            f"            out.append((i, x.{b}))\n    return out\n\n"
        )
    return "".join(out)


def _tool_json(r: random.Random) -> str:
    calls = []
    for i in range(60):
        args = {r.choice(_WORDS): r.choice([r.randint(0, 999), r.choice(_WORDS), True])
                for _ in range(r.randint(1, 4))}
        calls.append(json.dumps({"id": f"call_{i}", "name": r.choice(_TOOLS), "arguments": args}))
    return "\n".join(calls)


def _prose(r: random.Random) -> str:
    return " ".join(
        " ".join(r.choice(_WORDS) for _ in range(r.randint(6, 16))).capitalize() + "."
        for _ in range(150)
    )


def _wikitext(n_seq: int, seed: int, split: str = "test", pages: int = 3) -> list[str]:
    import httpx

    rows = []
    for off in range(0, 100 * pages, 100):
        for wait in (0.3, 5, 15, 30, 60, 120):  # the rows service answers 429 to a long burst of pages
            time.sleep(wait)
            r = httpx.get(_WIKI_URL.format(split=split) + str(off), timeout=30)
            if r.status_code != 429:
                break
        rows += r.raise_for_status().json()["rows"]
    lines = [x["row"]["text"].strip() for x in rows]
    lines = [t for t in lines if len(t) > 200 and not t.startswith("=")]
    random.Random(seed).shuffle(lines)
    if not lines:
        raise RuntimeError("wikitext slice came back empty")
    # Each sequence joins consecutive paragraphs so it fills seq_len tokens.
    per = max(1, len(lines) // max(n_seq, 1))
    return [" ".join(lines[i * per : (i + 1) * per]) for i in range(n_seq)]


def build_texts(n_seq: int, seed: int, categories=CATEGORIES, wiki_split: str = "test", wiki_pages: int = 3) -> list[tuple[str, str]]:
    """[(category, text)] with n_seq split round-robin over categories."""
    gens = {"code": _code, "tool_json": _tool_json, "prose": _prose}
    counts = {c: len(range(i, n_seq, len(categories))) for i, c in enumerate(categories)}
    out = []
    for c in categories:
        if c == "wikitext":
            out += [(c, t) for t in _wikitext(counts[c], seed, wiki_split, wiki_pages)]
        else:
            out += [(c, gens[c](random.Random(f"{seed}/{c}/{j}"))) for j in range(counts[c])]
    return out
