"""Grade the prefill screen (prefill-screen.md, config/09-prefill-screen.yaml).

Implements the predeclared reading rule and nothing else:

  ratio  = arm median TTFT / default median TTFT, per length
  paired = per round (`repeat`), arm TTFT / default TTFT of the same round
  invalid  an arm whose settings readback does not show its values (absent counts as not shown)
  gain     median ratio <= 0.90 and every paired ratio < 1
  slower   median ratio >= 1.05
  no effect  median ratio in [0.95, 1.05), or paired ratios that disagree in sign about 1
  between  anything else (0.90 < ratio < 0.95 with agreeing pairs); the rule is silent, so say so

Usage: python prefill_screen.py data/raw/prefill-screen-oq4h-hc8.jsonl
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict

EXPECTED = {
    "default": {"moe_expert_offload_enabled": False},
    "moe-f1.0": {"moe_expert_offload_enabled": True, "moe_expert_offload_resident_fraction": 1.0},
    "moe-f0.5": {"moe_expert_offload_enabled": True, "moe_expert_offload_resident_fraction": 0.5},
}


def classify(ratio: float, paired: list[float]) -> str:
    if ratio <= 0.90 and paired and all(p < 1 for p in paired):
        return "gain"
    if ratio >= 1.05:
        return "slower"
    signs = {p < 1 for p in paired}
    if 0.95 <= ratio < 1.05 or len(signs) > 1:
        return "no detectable effect"
    return "between thresholds (rule silent)"


def grade(rows: list[dict]) -> dict:
    ttft = defaultdict(dict)  # (arm, length) -> {round: [ttft]}
    readback = defaultdict(list)
    for r in rows:
        arm, length, _ = r["cell"].split("/")
        if r.get("ttft_s") is not None:
            ttft[(arm, length)].setdefault(r["repeat"], []).append(r["ttft_s"])
        readback[arm].append(r.get("model_settings") or {})
    valid = {}
    for arm, want in EXPECTED.items():
        got = readback.get(arm, [])
        valid[arm] = bool(got) and all(s.get(k) == v for s in got for k, v in want.items())
    med = {k: {rd: statistics.median(v) for rd, v in rounds.items()} for k, rounds in ttft.items()}
    out = {"valid": valid, "cells": {}}
    for length in sorted({k[1] for k in med}, key=lambda s: int(s.rstrip("k"))):
        base = med.get(("default", length), {})
        for arm in EXPECTED:
            if arm == "default":
                continue
            mine = med.get((arm, length), {})
            rounds = sorted(set(base) & set(mine))
            paired = [mine[r] / base[r] for r in rounds]
            ratio = statistics.median(mine.values()) / statistics.median(base.values()) if mine and base else None
            if not valid[arm] or not valid["default"]:
                verdict = "invalid (settings readback does not show the arm's values)"
            elif ratio is None:
                verdict = "no data"
            else:
                verdict = classify(ratio, paired)
            out["cells"][f"{arm}/{length}"] = {
                "median_ratio": ratio, "paired_ratios": paired, "verdict": verdict,
                "arm_median_ttft_s": statistics.median(mine.values()) if mine else None,
                "default_median_ttft_s": statistics.median(base.values()) if base else None}
    moe = [v["verdict"] for k, v in out["cells"].items()]
    out["note"] = ("neither offload arm gained: the wide step either did not engage or does not help here; "
                   "the screen cannot say which" if "gain" not in moe else None)
    return out


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        print(json.dumps(grade([json.loads(x) for x in f if x.strip()]), indent=2))
