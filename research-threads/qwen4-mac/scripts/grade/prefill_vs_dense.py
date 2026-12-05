"""Grade data/raw/prefill-vs-dense/ against the reading rule in prefill-vs-dense.md.

    python prefill_vs_dense.py <dir with prefill-vs-dense-<arm>.jsonl files>

R = median Qwen4 TTFT / median 27B TTFT per length, each Qwen4 arm against each 27B arm; paired R is the same
ratio per round (`repeat`). Bands, in the predeclared order:
  fewer than 3 paired rounds   no answer
  R >= 1.25                    Qwen4 slower
  R <= 0.5, every paired < 0.5   at least 2x faster
  0.5 < R <= 0.8, every paired <= 0.8   faster, by less than 2x
  0.8 < R < 1.25               no meaningful difference
  paired R on both sides of the threshold nearest R   no meaningful difference
  anything else                no verdict (R and the paired R are reported)
Validity, reported with every length: each arm's applied settings (`model_settings`) must show its values; prompt
token medians of the two arms within 10% (else tok/s is shown and R is not a like-for-like ratio); a
dense27b-prod cell under 8192 recorded tokens is ANE-only; dense27b-prod within 5% of dense27b-plain at 32K means
neither production setting is shown to engage.
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ARMS_27B = ("dense27b-plain", "dense27b-prod")
ARMS_Q4 = ("qwen4-oq4h", "qwen4-oq4e")
EXPECTED = {
    "dense27b-plain": {"mtp_enabled": True, "specprefill_enabled": False, "qwen35_ane_prefill_enabled": False},
    "dense27b-prod": {"mtp_enabled": True, "specprefill_enabled": True, "qwen35_ane_prefill_enabled": True},
    "qwen4-oq4h": {"mtp_enabled": True, "specprefill_enabled": False, "qwen4_ple_ssd_offload": False},
    "qwen4-oq4e": {"mtp_enabled": True, "specprefill_enabled": False, "qwen4_ple_ssd_offload": False},
}
ROUNDS = 3
SPEC_THRESHOLD = 8192


def band(r, paired):
    if len(paired) < ROUNDS:
        return f"no answer ({len(paired)} of {ROUNDS} paired rounds)"
    if r >= 1.25:
        return "Qwen4 slower"
    if r <= 0.5 and all(p < 0.5 for p in paired):
        return "at least 2x faster"
    if 0.5 < r <= 0.8 and all(p <= 0.8 for p in paired):
        return "faster, by less than 2x"
    if 0.8 < r < 1.25:
        return "no meaningful difference"
    nearest = min((0.5, 0.8, 1.25), key=lambda t: abs(r - t))
    if any(p < nearest for p in paired) and any(p >= nearest for p in paired):
        return "no meaningful difference (paired R straddle the nearer threshold)"
    return "no verdict"


def grade(rows):
    ttft, tokens, prefill_s, applied = defaultdict(dict), defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        arm, length, _ = r["cell"].split("/")
        ttft[(arm, length)][r["repeat"]] = r["ttft_s"]
        tokens[(arm, length)].append(r["prompt_tokens"])
        prefill_s[(arm, length)].append(r.get("prefill_s") or r["ttft_s"])
        applied[arm].append(r.get("model_settings") or {})
    valid = {arm: bool(applied[arm]) and all(s.get(k) == v for s in applied[arm] for k, v in want.items())
             for arm, want in EXPECTED.items()}
    lengths = sorted({k[1] for k in ttft}, key=lambda s: int(s.rstrip("k")))
    out = {"valid_arm_settings": valid, "cells": {}, "validity": {}}
    med = statistics.median
    for length in lengths:
        for a27 in ARMS_27B:
            for a4 in ARMS_Q4:
                x, y = ttft.get((a4, length), {}), ttft.get((a27, length), {})
                rounds = sorted(set(x) & set(y))
                paired = [x[i] / y[i] for i in rounds]
                r = med(x.values()) / med(y.values()) if x and y else None
                tok4, tok27 = med(tokens[(a4, length)]), med(tokens[(a27, length)])
                verdict = "no data" if r is None else (
                    "invalid (applied settings do not show the arm's values)"
                    if not (valid[a4] and valid[a27]) else band(r, paired))
                out["cells"][f"{a4} vs {a27}/{length}"] = {
                    "R": r, "paired_R": paired, "R_min": min(paired, default=None), "R_max": max(paired, default=None),
                    "verdict": verdict, "token_ratio": tok4 / tok27,
                    "like_for_like": abs(tok4 / tok27 - 1) <= 0.10,
                    "qwen4_median_ttft_s": med(x.values()) if x else None,
                    "dense_median_ttft_s": med(y.values()) if y else None,
                    "qwen4_prefill_tps": tok4 / med(prefill_s[(a4, length)]),
                    "dense_prefill_tps": tok27 / med(prefill_s[(a27, length)])}
        prod_tokens = med(tokens[("dense27b-prod", length)])
        out["validity"][length] = {"prod_prompt_tokens": prod_tokens,
                                   "prod_ran_specprefill_eligible": prod_tokens >= SPEC_THRESHOLD}
    p, q = ttft.get(("dense27b-prod", "32k"), {}), ttft.get(("dense27b-plain", "32k"), {})
    if p and q:
        out["validity"]["prod_vs_plain_32k"] = med(p.values()) / med(q.values())
        out["validity"]["prod_engages_at_32k"] = abs(med(p.values()) / med(q.values()) - 1) > 0.05
    return out


if __name__ == "__main__":
    rows = [json.loads(x) for f in sorted(Path(sys.argv[1]).glob("*.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    print(json.dumps(grade(rows), indent=2))
