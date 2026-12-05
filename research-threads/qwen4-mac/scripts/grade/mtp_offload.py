"""Grade data/raw/mtp-offload-oq4h-hc8.jsonl against the reading rule in mtp-offload.md.

    python mtp_offload.py <runs.jsonl> [--skip-round N]

R = (ssd-mtp1 / ssd-off) / (res-mtp1 / res-off), medians of decode_tps per kind and prompt length.
R >= 0.95: offload does not erode the MTP gain. R <= 0.90: it erodes it. Between: no claim. A cell is
invalid if any arm lacks rows, any row has reasoning_tokens other than 0, or an MTP row lacks accept_rate.
Separately flags cells where ssd-mtp1 decodes slower than res-off. --skip-round re-grades without a round.
"""
import json
import statistics
import sys
from collections import defaultdict

ARMS = ("res-off", "res-mtp1", "ssd-off", "ssd-mtp1")
STANDS, ERODES = 0.95, 0.90


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def verdict(r):
    if r >= STANDS:
        return "stands"
    if r <= ERODES:
        return "erodes"
    return "between"


def grade(rows, skip_rounds=()):
    cells = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["repeat"] in skip_rounds:
            continue
        arm, kind, tag = row["cell"].split("/")
        cells[(kind, tag)][arm].append(row)
    out = {}
    for key, arms in sorted(cells.items()):
        reasons = []
        for arm in ARMS:
            got = arms.get(arm, [])
            if not got:
                reasons.append(f"{arm}: no rows")
            if any(r["reasoning_tokens"] != 0 for r in got):
                reasons.append(f"{arm}: reasoning_tokens not 0")
            if arm.endswith("mtp1") and any(r["mtp"]["accept_rate"] is None for r in got):
                reasons.append(f"{arm}: accept_rate missing")
        if reasons:
            out[key] = {"valid": False, "reasons": reasons}
            continue
        med = {a: statistics.median(r["decode_tps"] for r in arms[a]) for a in ARMS}
        ratio = (med["ssd-mtp1"] / med["ssd-off"]) / (med["res-mtp1"] / med["res-off"])
        out[key] = {
            "valid": True, "medians": med, "R": ratio, "verdict": verdict(ratio),
            "ssd_mtp1_slower_than_res_off": med["ssd-mtp1"] < med["res-off"],
            "n": {a: len(arms[a]) for a in ARMS},
        }
    return out


def main(argv):
    path = argv[1]
    skip = tuple(int(argv[i + 1]) for i, a in enumerate(argv) if a == "--skip-round")
    result = grade(load(path), skip)
    print("| kind | len | res-off | res-mtp1 | ssd-off | ssd-mtp1 | R | reading | ssd-mtp1 < res-off |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for (kind, tag), g in result.items():
        if not g["valid"]:
            print(f"| {kind} | {tag} | invalid: {'; '.join(g['reasons'])} |")
            continue
        m = g["medians"]
        print(f"| {kind} | {tag} | " + " | ".join(f"{m[a]:.1f}" for a in ARMS)
              + f" | {g['R']:.3f} | {g['verdict']} | {'yes' if g['ssd_mtp1_slower_than_res_off'] else 'no'} |")


if __name__ == "__main__":
    main(sys.argv)
