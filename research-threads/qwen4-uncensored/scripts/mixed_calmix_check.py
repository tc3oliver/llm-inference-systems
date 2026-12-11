"""Paired per-category KL of a candidate against a baseline on one set, with the adoption rule applied.

    python -I mixed_calmix_check.py BASE_PERSEQ.npz CAND_PERSEQ.npz [--rule-cat zh_tw] [--min-rel 0.03]

Per category: baseline mean, candidate mean, relative change, 95% percentile interval of the paired difference over sequences (10,000 draws, seed 0).
Prints, for the rule category, whether the relative fall is at least --min-rel with an interval excluding zero, and which other categories rise with an interval excluding zero.
"""
import argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("base"); p.add_argument("cand"); p.add_argument("--rule-cat", default="zh_tw"); p.add_argument("--min-rel", type=float, default=0.03)
a = p.parse_args()
b, c = np.load(a.base), np.load(a.cand)
assert (b["cats"] == c["cats"]).all()
d = c["kl"] - b["kl"]
rng = np.random.default_rng(0)
worse = []
for cat in sorted(set(b["cats"])):
    m = b["cats"] == cat
    idx = np.flatnonzero(m)
    s = d[rng.choice(idx, size=(10000, len(idx)))].mean(axis=1)
    lo, hi = np.percentile(s, [2.5, 97.5])
    rel = d[m].mean() / b["kl"][m].mean()
    print(f"{cat:14s} n={m.sum():3d} base {b['kl'][m].mean():.5f} cand {c['kl'][m].mean():.5f} rel {rel:+.3%} diff {d[m].mean():+.5f} [{lo:+.5f},{hi:+.5f}]")
    if cat != a.rule_cat and lo > 0:
        worse.append(cat)
    if cat == a.rule_cat:
        ok = rel <= -a.min_rel and hi < 0
        print(f"  rule category {cat}: falls by >= {a.min_rel:.0%} with interval excluding zero: {ok}")
print("other categories that rise with an interval excluding zero:", worse or "none")
