"""Predicted KL of a combined plan as the sum of its components' per-sequence differences to oQ4e, with a paired bootstrap interval; predicted bytes likewise.

    python -I mixed_predict.py DATA_DIR NAME COMPONENT [COMPONENT ...]

Each COMPONENT is an arm name with a mixed-perseq-<arm>.npz and an entry in mixed-sizes.json. Additivity is an assumption until the combined plan is scored;
the check on one scored combination (gu128 + down5) is in the findings.
"""
import json, sys
from pathlib import Path
import numpy as np

d, name, *comps = sys.argv[1:]
d = Path(d)
base = np.load(d / "mixed-perseq-oQ4e.npz")
sz = json.loads((d / "mixed-sizes.json").read_text())["arms"]
diff = sum(np.load(d / f"mixed-perseq-{c}.npz")["kl"] - base["kl"] for c in comps)
rng = np.random.default_rng(0)
n = len(diff)
bs = diff[rng.integers(0, n, size=(10000, n))].mean(axis=1)
cats = base["cats"]
by = {c: float(diff[cats == c].mean()) for c in sorted(set(cats))}
extra = sum(sz[c] - sz["oQ4e"] for c in comps)
k0 = float(base["kl"].mean())
print(f"{name}: bytes {sz['oQ4e'] + extra:,d} ({100 * extra / sz['oQ4e']:+.2f}%)  KL {k0 + diff.mean():.5f} (diff {diff.mean():+.5f} [{np.percentile(bs, 2.5):+.5f},{np.percentile(bs, 97.5):+.5f}], {diff.mean() / k0:+.1%})")
print("  per category diff:", {c: round(v, 5) for c, v in by.items()})
pred = d / "mixed-predictions.json"
allp = json.loads(pred.read_text()) if pred.exists() else {}
allp[name] = {"components": comps, "bytes": sz["oQ4e"] + extra, "pct_size": 100 * extra / sz["oQ4e"], "kl": k0 + float(diff.mean()), "diff": float(diff.mean()),
              "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "rel": float(diff.mean() / k0), "by_category": by,
              "kind": "predicted as the sum of per-sequence differences of the components; additivity assumed"}
pred.write_text(json.dumps(allp, indent=1))
