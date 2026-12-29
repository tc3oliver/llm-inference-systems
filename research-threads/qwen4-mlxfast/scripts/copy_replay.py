"""Replay (context, output) token pairs through context-copy proposers.

No model runs. Under greedy verification a copy cycle emits the matching
prefix plus one token; any other cycle is an MTP cycle that emits ``rate``
tokens on average. The extensions follow ideas from mlx.fast (MIT); the base
rule is oMLX's ``context_copy.py`` (Apache-2.0), imported from a path given on
the command line and not copied here.
mlx.fast: https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine at
0e4fb1be, MIT, Layr Labs; the ideas were re-implemented, no code was copied.

The corpus is private: nothing but aggregate counts is printed or written.
"""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import json
import random
import sys
from array import array
from pathlib import Path

WIDE_COST = 1 / 0.55  # a 16-row window against an 8-row one
NARROW = 7
CONTEXT_CAP = 128_000


def prefix_len(draft, truth, at):
    m = 0
    while m < len(draft) and at + m < len(truth) and draft[m] == truth[at + m]:
        m += 1
    return m


def simulate(context, output, proposer, rate):
    """Counts for one turn. ``proposer`` has extend/propose/observe."""
    c = {"cycles": 0, "cost": 0.0, "copy_cycles": 0, "drafted": 0, "accepted": 0, "tokens": 0}
    history = list(context) + output[:1]  # the first token comes from prefill
    new, i, carry = [], 1, 0.0
    while i < len(output):
        proposer.extend(history, new)
        history.extend(new)
        draft = proposer.propose(output, i)
        if draft:
            m = prefix_len(draft, output, i)
            proposer.observe(m, len(draft))
            emit = m + 1
            c["copy_cycles"] += 1
            c["drafted"] += len(draft)
            c["accepted"] += m
            c["cost"] += WIDE_COST if len(draft) > NARROW else 1.0
        else:
            carry += rate
            emit = int(carry)
            carry -= emit
            c["cost"] += 1.0
        new = output[i : i + emit]
        i += len(new)
        c["tokens"] += len(new)
        c["cycles"] += 1
    return c


class NoCopy:
    def extend(self, history, new):
        pass

    def propose(self, truth, at):
        return []

    def observe(self, accepted, drafted):
        pass


class Oracle(NoCopy):
    """Longest earlier occurrence of the true continuation, if it beats MTP."""

    def __init__(self, rate, max_copy=15):
        self.rate, self.max_copy, self.buf = rate, max_copy, None

    def extend(self, history, new):
        if self.buf is None:
            self.buf = array("I", history).tobytes()
        self.buf += array("I", new).tobytes()

    def propose(self, truth, at):
        want = array("I", truth[at : at + self.max_copy]).tobytes()
        pos, best = 0, 0
        for m in range(1, len(want) // 4 + 1):
            pos = self.buf.find(want[: 4 * m], pos)
            while pos >= 0 and pos % 4:
                pos = self.buf.find(want[: 4 * m], pos + 1)
            if pos < 0:
                break
            best = m
        # m accepted drafts emit m + 1 tokens.
        return truth[at : at + best] if best and best + 1 > self.rate else []


def splice(source, truth, at, width, skips=range(2, 17)):
    """Best draft made of ``source`` with at most one run of tokens left out."""
    best = source[:width]
    best_m = prefix_len(best, truth, at)
    # Only a skip that starts where the plain draft first misses can help most.
    for d in skips:
        for k in range(max(0, best_m - d), best_m + 1):
            draft = source[:k] + source[k + d : d + width]
            if prefix_len(draft, truth, at) > prefix_len(best, truth, at):
                best = draft
    return best


def make_variant(base_module, *, short=None, realign=False, omission=False):
    """The current rule plus the chosen extensions. ``short``: "gated"/"ungated"."""
    Base = base_module.ContextCopy

    class Variant(Base):
        def __init__(self):
            super().__init__(wide_window=True)
            self.short_quiet = self.short_misses = 0
            self.is_short = False
            self.resume = None  # (start, delta, match length before the break)

        def extend(self, history, new):
            super().extend(history, new)

        def _ends(self, pos):
            """Newest earlier end positions of the 3-gram ending at ``pos``."""
            ids = self._ids
            key = base_module._key(ids[pos - 2], ids[pos - 1], ids[pos])
            out = [e for e in reversed(self._recent.get(key, ())) if e < pos][:32]
            if len(out) < 32:
                lo, hi = self._sorted_keys.searchsorted(key, "left"), self._sorted_keys.searchsorted(key, "right")
                for e in reversed(self._sorted_ends[lo:hi].tolist()):
                    if e < pos:
                        out.append(e)
                        if len(out) == 32:
                            break
            return out

        def _match(self, end, pos):
            ids = self._ids
            n, cap = 3, min(64, end + 1)
            while n < cap and ids[end - n] == ids[pos - n]:
                n += 1
            return n

        def _best(self, pos):
            return max(((self._match(e, pos), e) for e in self._ends(pos)), default=(0, -1))

        def propose(self, truth, at):
            self.is_short = False
            if self._quiet:
                return Base.propose(self, 15)
            resumed = self._resumed() if realign else []
            draft = resumed or Base.propose(self, 15)
            if not draft and short:
                draft = self._short(truth[at])
            if not draft and realign:
                draft = self._realigned(truth[at])
            if draft and omission:
                length, end = self._best(len(self._ids) - 1)
                if length == 64 and self._ids[end + 1 : end + 1 + len(draft)] == draft:
                    draft = splice(self._ids[end + 1 : end + 33], truth, at, len(draft))
            return draft

        def observe(self, accepted, drafted):
            if not self.is_short:
                return super().observe(accepted, drafted)
            self._wide = False
            if accepted:
                self.short_misses = 0
                return
            self.short_misses += 1
            if self.short_misses >= 2:
                self.short_misses, self.short_quiet = 0, 16

        def _short(self, head):
            if self.short_quiet:
                self.short_quiet -= 1
                return []
            if len(self._ids) <= 12:
                return []
            length, end = self._best(len(self._ids) - 1)
            if not 6 <= length < 12:
                return []
            draft = self._ids[end + 1 : end + 1 + NARROW]
            if len(draft) < 2 or (short == "gated" and draft[0] != head):
                return []
            self.is_short = True
            return draft

        def _resumed(self):
            if self.resume is None:
                return []
            start, delta, before = self.resume
            ids = self._ids
            if any(ids[p] != ids[p - delta] for p in range(start, len(ids))):
                self.resume = None
                return []
            run = len(ids) - start
            if not run:
                return []
            take = 15 if self._wide and before + run >= 64 else NARROW
            draft = ids[len(ids) - delta : len(ids) - delta + take]
            return draft if len(draft) >= 2 else []

        def _realigned(self, head):
            ids = self._ids
            tail = len(ids) - 1
            for since in range(9):
                pe = tail - since - 1
                if pe < 14:
                    return []
                replaced = ids[tail - since]
                hits = [(self._match(e, pe), e) for e in self._ends(pe) if ids[e + 1] != replaced]
                length, end = max(hits, key=lambda h: h[0], default=(0, -1))
                if length >= 12:
                    break
            else:
                return []
            nominal = end + 2 + since
            best = None
            for q in range(max(1, nominal - 8), min(len(ids) - 2, nominal + 8, tail - 1) + 1):
                if ids[q] != head:
                    continue
                back = 0
                while back < since and q - 1 - back >= 0 and ids[tail - back] == ids[q - 1 - back]:
                    back += 1
                fits = q - 1 - since >= 0 and ids[q - 1 - since] == replaced
                key = (-back, not fits, abs(q - nominal))
                if best is None or key < best[0]:
                    best = (key, q)
            if best is None:
                return []
            q = best[1]
            draft = ids[q : min(len(ids), q + NARROW)]
            if len(draft) < 2:
                return []
            self.resume = (len(ids), len(ids) - q, length)
            return draft

    return Variant


def turns(transcript):
    """Yield ``(preceding segments, output parts)`` per assistant message.

    A segment is ``(role, text)``; an output part is ``("text", str)`` or
    ``("tool", name, input)``. The lists are shared and only grow, so the
    caller records lengths. A compaction summary starts a new conversation.
    """
    segments, open_id, parts = [], None, []

    def render(content):
        if isinstance(content, str):
            return content
        return "\n".join(
            b.get("text", "") if b.get("type") == "text" else render(b.get("content", ""))
            for b in content or []
        )

    def flush():
        nonlocal parts, open_id
        if parts:
            yield segments, len(segments), parts
            segments.extend(("assistant", p) for p in parts)
        parts, open_id = [], None

    with open(transcript, errors="replace") as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            kind = entry.get("type")
            message = entry.get("message")
            if kind not in ("user", "assistant") or entry.get("isSidechain") or not message:
                continue
            if entry.get("isCompactSummary"):
                yield from flush()
                segments = []
            if kind == "assistant":
                if message.get("id") != open_id:
                    yield from flush()
                    open_id = message.get("id")
                for block in message.get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(("text", block.get("text", "")))
                    elif isinstance(block, dict) and block.get("type") == "tool_use":
                        parts.append(("tool", block.get("name", ""), block.get("input") or {}))
            else:
                yield from flush()
                text = render(message.get("content"))
                if text:
                    segments.append(("user", text))
        yield from flush()


def part_text(part, tool_format):
    if part[0] == "text":
        return part[1]
    _, name, arguments = part
    if tool_format == "json":
        return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    body = "".join(
        f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n"
        for k, v in arguments.items()
    )
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def load_tokenizer(model_dir):
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    tree = ast.parse((model_dir / "tokenization_qwen4.py").read_text())
    pattern = next(
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "pat_str"
    )
    ranks = load_tiktoken_bpe(str(model_dir / "tiktoken.model"))
    encoding = tiktoken.Encoding("qwen4", pat_str=pattern, mergeable_ranks=ranks, special_tokens={})
    return encoding.encode_ordinary


def sample_corpus(root, per_project, total, seed):
    """Seeded sample of (transcript, turn index), at most ``per_project`` each."""
    rng = random.Random(seed)
    chosen = []
    for project in sorted(p for p in root.iterdir() if p.is_dir()):
        found = [
            (f, k)
            for f in sorted(project.glob("*.jsonl"))
            for k, _ in enumerate(turns(f))
        ]
        chosen += rng.sample(found, min(per_project, len(found)))
    return rng.sample(chosen, min(total, len(chosen)))


def build_pairs(sample, encode, tool_format):
    wanted = {}
    for f, k in sample:
        wanted.setdefault(f, set()).add(k)
    pairs = []
    for f, ks in sorted(wanted.items()):
        cache, previous = {}, None
        for k, (segments, upto, parts) in enumerate(turns(f)):
            # A compaction starts a new list; holding it keeps its id unique.
            if segments is not previous:
                cache, previous = {}, segments
            if k not in ks:
                continue
            context = []
            for j in range(upto - 1, -1, -1):
                key = (id(segments), j)
                if key not in cache:
                    role, body = segments[j]
                    if role == "assistant":
                        body = part_text(body, tool_format)
                    cache[key] = encode(f"\n{role}\n{body}")
                context[:0] = cache[key]
                if len(context) >= CONTEXT_CAP:
                    break
            output = encode("\n".join(part_text(p, tool_format) for p in parts))
            if len(output) >= 2:
                pairs.append((context[-CONTEXT_CAP:], output))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--context-copy", required=True, type=Path, help="oMLX context_copy.py")
    ap.add_argument("--model-dir", required=True, type=Path, help="Qwen4 tokenizer files")
    ap.add_argument("--transcripts", type=Path, default=Path.home() / ".claude" / "projects")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--turns", type=int, default=450)
    ap.add_argument("--per-project", type=int, default=90)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--rate", type=float, default=2.2)
    ap.add_argument("--rate-sensitivity", type=float, nargs="*", default=[1.8, 2.8])
    args = ap.parse_args()

    sys.dont_write_bytecode = True  # the imported file lives in a deployed tree
    spec = importlib.util.spec_from_file_location("context_copy", args.context_copy)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)

    variants = {
        "no_copy": NoCopy,
        "current": make_variant(base),
        "short_gated": make_variant(base, short="gated"),
        "short_ungated": make_variant(base, short="ungated"),
        "realign": make_variant(base, realign=True),
        "omission": make_variant(base, omission=True),
        "all": make_variant(base, short="gated", realign=True, omission=True),
        "oracle": None,
    }
    encode = load_tokenizer(args.model_dir)
    sample = sample_corpus(args.transcripts, args.per_project, args.turns, args.seed)
    projects = len({f.parent for f, _ in sample})

    rows = []
    for tool_format, rates in (("xml", [args.rate, *args.rate_sensitivity]), ("json", [args.rate])):
        pairs = build_pairs(sample, encode, tool_format)
        for rate in rates:
            totals = {}
            for name, factory in variants.items():
                total = {}
                for context, output in pairs:
                    proposer = factory() if factory else Oracle(rate)
                    for key, value in simulate(context, output, proposer, rate).items():
                        total[key] = total.get(key, 0) + value
                totals[name] = total
                print(tool_format, rate, name, file=sys.stderr, flush=True)
            ref = totals["current"]
            for name, t in totals.items():
                rows.append(
                    {
                        "tool_format": tool_format,
                        "mtp_tokens_per_cycle": rate,
                        "variant": name,
                        "projects": projects,
                        "turns": len(pairs),
                        "output_tokens": t["tokens"],
                        "context_tokens": sum(len(c) for c, _ in pairs),
                        "cycles": t["cycles"],
                        "cost": round(t["cost"], 1),
                        "cycle_reduction_pct": round(100 * (1 - t["cycles"] / ref["cycles"]), 2),
                        "cost_reduction_pct": round(100 * (1 - t["cost"] / ref["cost"]), 2),
                        "copy_cycles": t["copy_cycles"],
                        "drafted": t["drafted"],
                        "accepted": t["accepted"],
                    }
                )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        share = 100 * r["copy_cycles"] / r["cycles"]
        accept = 100 * r["accepted"] / r["drafted"] if r["drafted"] else 0
        print(
            f"{r['tool_format']} {r['mtp_tokens_per_cycle']} {r['variant']:14} cycles={r['cycles']} "
            f"cost={r['cost']} dcycles={r['cycle_reduction_pct']}% dcost={r['cost_reduction_pct']}% "
            f"copy_share={share:.1f}% accept={accept:.1f}% turns={r['turns']} projects={r['projects']} "
            f"out={r['output_tokens']} ctx={r['context_tokens']}"
        )


if __name__ == "__main__":
    main()
