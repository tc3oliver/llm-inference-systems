"""Grade the MTP tuning screen exactly as research-threads/qwen4-mac/mtp-tuning.md predeclared it.

    python mtp_tuning.py data/raw/mtp-tuning-oq4h-hc8.jsonl

Rows: exp qwen4-mac-mtp-tuning, cell "<arm>/<kind>/1k", repeat = round. Arms off, fixed1, adapt2, adapt3; kinds code, prose;
rounds 0-3. Prints one JSON object with the numbers and the verdicts; exits 2 if the data are incomplete.

Predeclared rules, as implemented:
- ratio = decode_tps over the `off` decode_tps of the same kind and round.
- Beats fixed1 (prose decides; code is reported with the same rule, for information only): the arm's median ratio is
  at least 3% above fixed1's median ratio (arm / fixed1 >= 1.03) AND the arm's ratio is above fixed1's in at least 3 of 4 rounds.
- Controller instability, per adaptive arm and kind: spread = max - min over the rounds. "machine" if the adaptive arm swings at
  all and fixed1's decode-ratio spread is at least as wide (checked first: the predeclaration names it as the reading
  that overrides);
  else "controller" if the adaptive acceptance spread is above 0.05 and fixed1's acceptance spread below 0.01; else "neither".
"""
import json
import statistics
import sys
from collections import defaultdict

EXP = "qwen4-mac-mtp-tuning"
ARMS = ("off", "fixed1", "adapt2", "adapt3")
KINDS = ("code", "prose")
ROUNDS = (0, 1, 2, 3)
MARGIN = 1.03
MIN_ROUNDS = 3
ACCEPT_SPREAD = 0.05
FIXED_ACCEPT_SPREAD = 0.01


def load(rows):
    cells = {}
    for r in rows:
        if r.get("exp") != EXP:
            continue
        arm, kind, _ = r["cell"].split("/")
        key = (arm, kind, int(r["repeat"]))
        if key in cells:
            raise ValueError(f"duplicate row {key}")
        accept = (r.get("mtp") or {}).get("accept_rate")
        cells[key] = {"tps": r.get("decode_tps"), "accept": accept}
    return cells


def missing(cells):
    gaps = []
    for arm in ARMS:
        for kind in KINDS:
            for rnd in ROUNDS:
                c = cells.get((arm, kind, rnd))
                if c is None or c["tps"] is None or (arm != "off" and c["accept"] is None):
                    gaps.append((arm, kind, rnd))
    return gaps


def spread(values):
    return max(values) - min(values)


def grade(cells):
    gaps = missing(cells)
    if gaps:
        return {"complete": False, "missing": [list(g) for g in gaps]}
    out = {"complete": True, "ratios": {}, "accept": {}, "beats_fixed1": {}, "instability": {}}
    ratio = {
        (a, k, n): cells[(a, k, n)]["tps"] / cells[("off", k, n)]["tps"]
        for a in ARMS[1:] for k in KINDS for n in ROUNDS
    }
    for a in ARMS[1:]:
        for k in KINDS:
            rs = [ratio[(a, k, n)] for n in ROUNDS]
            ac = [cells[(a, k, n)]["accept"] for n in ROUNDS]
            out["ratios"][f"{a}/{k}"] = {"per_round": rs, "median": statistics.median(rs), "spread": spread(rs)}
            out["accept"][f"{a}/{k}"] = {"per_round": ac, "median": statistics.median(ac), "spread": spread(ac)}
    for a in ("adapt2", "adapt3"):
        for k in KINDS:
            med = out["ratios"][f"{a}/{k}"]["median"] / out["ratios"][f"fixed1/{k}"]["median"]
            wins = sum(ratio[(a, k, n)] > ratio[("fixed1", k, n)] for n in ROUNDS)
            out["beats_fixed1"][f"{a}/{k}"] = {
                "median_vs_fixed1": med, "rounds_higher": wins,
                "beats": med >= MARGIN and wins >= MIN_ROUNDS,
            }
            fixed_r, adapt_r = out["ratios"][f"fixed1/{k}"]["spread"], out["ratios"][f"{a}/{k}"]["spread"]
            fixed_a, adapt_a = out["accept"][f"fixed1/{k}"]["spread"], out["accept"][f"{a}/{k}"]["spread"]
            if adapt_r > 0 and fixed_r >= adapt_r:
                reading = "machine"
            elif adapt_a > ACCEPT_SPREAD and fixed_a < FIXED_ACCEPT_SPREAD:
                reading = "controller"
            else:
                reading = "neither"
            out["instability"][f"{a}/{k}"] = {
                "ratio_spread": adapt_r, "fixed1_ratio_spread": fixed_r,
                "accept_spread": adapt_a, "fixed1_accept_spread": fixed_a, "reading": reading,
            }
    winners = [k.split("/")[0] for k, v in out["beats_fixed1"].items() if k.endswith("/prose") and v["beats"]]
    out["verdict"] = {
        "prose_arms_beating_fixed1": winners,
        "card_recommendation_stands": not winners,
    }
    return out


def main(argv):
    with open(argv[1]) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    result = grade(load(rows))
    print(json.dumps(result, indent=2))
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
