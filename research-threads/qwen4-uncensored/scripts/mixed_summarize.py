"""Paired KL of mixed-precision arms against our oQ4e on the selection set, from the per-sequence files.

    python -I mixed_summarize.py DATA_DIR OUT.json ARM [ARM ...]

Reads DATA_DIR/mixed-perseq-<arm>.npz and mixed-perseq-oQ4e.npz (full-vocabulary KL per sequence), DATA_DIR/mixed-sizes.json and
mixed-overlap-selection.json. For each arm: mean KL overall and per category, the paired difference to oQ4e with a 95% percentile interval over
sequences (10,000 draws, seed 0), the same excluding the sequences that share a 32-token window with the calibration texts, and size.
"""
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
base = np.load(d / "mixed-perseq-oQ4e.npz")
kl0, cats = base["kl"], base["cats"]
sizes = json.loads((d / "mixed-sizes.json").read_text())
drop = set(json.loads((d / "mixed-overlap-selection.json").read_text())["qwen4u-selection-v1"])
keep = np.array([i not in drop for i in range(len(kl0))])
rng = np.random.default_rng(0)
B = rng.integers(0, len(kl0), size=(10000, len(kl0)))


def ci(diff, mask):
    idx = np.flatnonzero(mask)
    draws = rng.choice(idx, size=(10000, len(idx))) if mask is not None else B
    m = diff[draws].mean(axis=1)
    return float(diff[idx].mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


out = {"oQ4e": {"kl_all": float(kl0.mean()), **{f"kl_{c}": float(kl0[cats == c].mean()) for c in sorted(set(cats))}}}
for arm in sys.argv[3:]:
    z = np.load(d / f"mixed-perseq-{arm}.npz")
    assert (z["cats"] == cats).all() and z["kl_kind"] == base["kl_kind"]
    diff = z["kl"] - kl0
    allm = np.ones(len(kl0), bool)
    r = {"kl_all": float(z["kl"].mean()), "diff_all": ci(diff, allm), "diff_all_excl_overlap": ci(diff, keep),
         "bytes": sizes["arms"][arm], "pct_size": sizes["pct_vs_oQ4e"][arm]}
    for c in sorted(set(cats)):
        r[f"kl_{c}"] = float(z["kl"][cats == c].mean())
        r[f"diff_{c}"] = ci(diff, cats == c)
    r["gain_per_gb_all"] = -r["diff_all"][0] / ((r["bytes"] - sizes["arms"]["oQ4e"]) / 1e9) if r["bytes"] != sizes["arms"]["oQ4e"] else None
    out[arm] = r
    print(f"{arm:14s} KL {r['kl_all']:.5f} diff {r['diff_all'][0]:+.5f} [{r['diff_all'][1]:+.5f},{r['diff_all'][2]:+.5f}]  excl-overlap {r['diff_all_excl_overlap'][0]:+.5f}"
          f"  zh_tw {r['diff_zh_tw'][0]:+.5f}  size {r['pct_size']:+.2f}%")
json.dump(out, open(sys.argv[2], "w"), indent=1)
