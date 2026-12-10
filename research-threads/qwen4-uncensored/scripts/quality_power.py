"""Sequences needed to detect a relative KL difference between two builds, from per-sequence KL files.

    python quality_power.py perseq-A.npz perseq-B.npz ... [--rel 0.03] [--alpha 0.05] [--power 0.8] [--tests 1]
                            [--max-rel-gap 0.10] [--out power.json]

For every pair of files (same reference cache) the per-sequence difference d_i = KL_A,i - KL_B,i has standard deviation
sd_d; a paired z test with a true mean difference of rel * mean KL needs n = ((z_{1-alpha/2m} + z_{power}) sd_d / delta)^2
sequences (m = number of comparisons, Bonferroni). The spread of d_i grows with how different the builds are, so the
planning value is the 90th percentile of sd_d / mean KL over pairs whose relative gap is at most --max-rel-gap, which
is the regime a 3% test is about. Sequences are weighted equally; they are equal length.
"""
import argparse
import itertools
import json
from statistics import NormalDist

import numpy as np


def n_needed(cv_d: float, rel: float, alpha: float, power: float, tests: int) -> float:
    z = NormalDist().inv_cdf
    return ((z(1 - alpha / (2 * tests)) + z(power)) * cv_d / rel) ** 2


def mde(cv_d: float, n: int, alpha: float, power: float, tests: int) -> float:
    z = NormalDist().inv_cdf
    return (z(1 - alpha / (2 * tests)) + z(power)) * cv_d / n**0.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--rel", type=float, default=0.03)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--tests", type=int, default=1)
    p.add_argument("--max-rel-gap", type=float, default=0.10)
    p.add_argument("--out")
    a = p.parse_args()
    D = {f: np.load(f, allow_pickle=False) for f in a.files}
    rows = []
    for f, g in itertools.combinations(D, 2):
        x, y = D[f]["kl"], D[g]["kl"]
        m = (x.mean() + y.mean()) / 2
        d = x - y
        rows.append({"a": f, "b": g, "n_seq": int(len(x)), "mean_kl": float(m), "rel_gap": float(abs(d.mean()) / m),
                     "cv_d": float(d.std(ddof=1) / m)})
    near = [r["cv_d"] for r in rows if r["rel_gap"] <= a.max_rel_gap]
    plan = float(np.percentile(near, 90)) if near else None
    out = {"alpha": a.alpha, "power": a.power, "tests": a.tests, "rel": a.rel, "max_rel_gap": a.max_rel_gap,
           "pairs": rows, "n_pairs_in_regime": len(near), "cv_d_plan": plan,
           "n_needed": n_needed(plan, a.rel, a.alpha, a.power, a.tests) if plan else None}
    print(json.dumps(out, indent=1) if not a.out else f"cv_d_plan {plan:.3f} n_needed {out['n_needed']:.0f}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
