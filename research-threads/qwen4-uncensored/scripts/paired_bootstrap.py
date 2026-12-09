"""Paired bootstrap over sequences for two quant_kl --per-seq files.

    python paired_bootstrap.py A.npz B.npz [--draws 10000] [--seed 0]

Resamples sequence indices with replacement (the same indices for A and B, so the pairing is kept) and
reports the mean of A-B with a 95% percentile interval, for mean KL and top-1 agreement, overall and per
category. Sequences are equal length, so a mean of per-sequence means equals the token mean.
"""
import argparse
import json

import numpy as np


def boot(a, b, idx):
    d = (a - b)[idx].mean(axis=1)
    return {"diff": float((a - b).mean()), "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    x = p.parse_args()
    A, B = np.load(x.a, allow_pickle=False), np.load(x.b, allow_pickle=False)
    assert (A["cats"] == B["cats"]).all(), "different reference caches"
    rng = np.random.default_rng(x.seed)
    out = {"n_seq": int(len(A["kl"])), "draws": x.draws, "seed": x.seed}
    for name, sel in [("all", np.arange(len(A["kl"])))] + [(c, np.flatnonzero(A["cats"] == c)) for c in sorted(set(A["cats"]))]:
        idx = rng.integers(0, len(sel), (x.draws, len(sel)))
        out[name] = {"n_seq": int(len(sel)),
                     **{m: boot(A[m][sel], B[m][sel], idx) for m in ("kl", "top1")}}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
