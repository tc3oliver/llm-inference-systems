"""Grade data/raw/concurrency-oq4h-hc8.jsonl against the reading rule in concurrency.md.

    python concurrency.py <runs.jsonl> [--skip-round N]

Benefit at concurrency c = median group_output_tps(mtp1) / median group_output_tps(off), one value per group
(the slots of a group share it). Predeclared grade is at c4: 1.05 or more, MTP stays useful; 0.95 or less, MTP
hurts; between, no difference claimed. c1 and c2 get the same labels for reading only. A cell is invalid
unless every slot has reasoning_tokens 0 and 256 output tokens and each round has all c slots. Scaling
(group_output_tps over the same arm's c1) and the median per-request decode_tps are reported, not graded.
"""
import json
import statistics
import sys
from collections import defaultdict

USEFUL, HURTS = 1.05, 0.95
GRADED_C = 4
OUTPUT_TOKENS = 256


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def label(b):
    return "useful" if b >= USEFUL else "hurts" if b <= HURTS else "no difference claimed"


def grade(rows, skip_rounds=()):
    cells = defaultdict(list)
    for row in rows:
        if row["repeat"] not in skip_rounds:
            cells[row["cell"]].append(row)
    stats = {}
    for cell, rs in cells.items():
        arm, c = cell.rsplit("/c", 1)
        c = int(c)
        reasons = []
        if any(r["reasoning_tokens"] != 0 for r in rs):
            reasons.append("reasoning_tokens not 0")
        if any(r["output_tokens"] != OUTPUT_TOKENS for r in rs):
            reasons.append(f"output_tokens not {OUTPUT_TOKENS}")
        by_round = defaultdict(list)
        for r in rs:
            by_round[r["repeat"]].append(r)
        if any(len(g) != c for g in by_round.values()):
            reasons.append(f"a round lacks slots (need {c})")
        if any(r["group_output_tps"] is None for r in rs):
            reasons.append("group_output_tps missing")
        if reasons:
            stats[(arm, c)] = {"valid": False, "reasons": reasons}
            continue
        stats[(arm, c)] = {
            "valid": True,
            "agg": statistics.median(g[0]["group_output_tps"] for g in by_round.values()),
            "per_request": statistics.median(r["decode_tps"] for r in rs),
            "rounds": len(by_round),
        }
    out = {}
    for c in sorted({c for _, c in stats}):
        a, b = stats.get(("mtp-off", c)), stats.get(("mtp1", c))
        if not (a and b and a["valid"] and b["valid"]):
            out[c] = {"valid": False}
            continue
        benefit = b["agg"] / a["agg"]
        out[c] = {"valid": True, "benefit": benefit, "label": label(benefit), "graded": c == GRADED_C,
                  "off": a, "mtp1": b}
    for arm in ("mtp-off", "mtp1"):
        base = stats.get((arm, 1))
        for c in (1, 2, 4):
            s = stats.get((arm, c))
            if s and s["valid"] and base and base["valid"]:
                s["scaling"] = s["agg"] / base["agg"]
    return {"levels": out, "cells": stats}


def main(argv):
    skip = tuple(int(argv[i + 1]) for i, a in enumerate(argv) if a == "--skip-round")
    g = grade(load(argv[1]), skip)
    print("| c | off agg tok/s | mtp1 agg tok/s | benefit | reading | off per-req | mtp1 per-req | scaling off / mtp1 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for c, v in g["levels"].items():
        if not v["valid"]:
            print(f"| {c} | invalid: {g['cells'].get(('mtp-off', c))} {g['cells'].get(('mtp1', c))} |")
            continue
        o, m = v["off"], v["mtp1"]
        tag = " (graded)" if v["graded"] else ""
        print(f"| {c} | {o['agg']:.1f} | {m['agg']:.1f} | {v['benefit']:.3f} | {v['label']}{tag} | "
              f"{o['per_request']:.1f} | {m['per_request']:.1f} | "
              f"{o.get('scaling', float('nan')):.2f} / {m.get('scaling', float('nan')):.2f} |")


if __name__ == "__main__":
    main(sys.argv)
