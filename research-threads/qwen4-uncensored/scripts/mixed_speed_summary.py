"""Paired decode-speed ratio of mixed-precision arms against a control, from `mtp_multiprompt.py` rows.

    python -I mixed_speed_summary.py ROWS.jsonl OUT.json CONTROL ARM [ARM ...] [--hold-rows N]

Rows are appended hold after hold (N rows each, default 80 = 5 arms x 2 settings x 8 prompts); a prompt is identified by (hold, kind, j) and is the same
for every arm of a hold. Per arm and setting: geometric mean of the per-prompt ratio arm / control with a 95% percentile interval over prompts (10,000 draws,
seed 0), the median acceptance (accepted / drafted) at depth 2 and the number of prompt pairs. Rows with an output shorter than 256 tokens are kept (the
generated prompts reach the cap).
"""
import json
import sys
from collections import defaultdict
from statistics import median

import numpy as np

path, out, control, *arms = sys.argv[1:]
hold_rows = 80
rows = [json.loads(line) for line in open(path)]
tps = defaultdict(dict)
acc = defaultdict(list)
for i, r in enumerate(rows):
    key = (i // hold_rows, r["kind"], r["j"], r["setting"])
    tps[r["model"]][key] = r["decode_tps"]
    if r["setting"] == "d2" and r["drafted"]:
        acc[r["model"]].append(r["accepted"] / r["drafted"])
rng = np.random.default_rng(0)
res = {}
for arm in arms:
    for st in ("off", "d2"):
        keys = [k for k in tps[arm] if k[3] == st and k in tps[control]]
        ratio = np.array([tps[arm][k] / tps[control][k] for k in keys])
        lg = np.log(ratio)
        m = np.exp(rng.choice(lg, size=(10000, len(lg))).mean(axis=1))
        res[f"{arm}/{st}"] = {"n": len(keys), "ratio": float(np.exp(lg.mean())), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)),
                              "control_median_tps": median(tps[control][k] for k in keys), "arm_median_tps": median(tps[arm][k] for k in keys),
                              "accept_median_arm": median(acc[arm]) if st == "d2" and acc[arm] else None,
                              "accept_median_control": median(acc[control]) if st == "d2" and acc[control] else None}
        r = res[f"{arm}/{st}"]
        print(f"{arm:10s} {st:4s} n={r['n']} ratio {r['ratio']:.3f} [{r['lo']:.3f},{r['hi']:.3f}] tps {r['arm_median_tps']:.1f} vs {r['control_median_tps']:.1f}"
              + (f"  accept {r['accept_median_arm']:.3f} vs {r['accept_median_control']:.3f}" if r["accept_median_arm"] else ""))
json.dump(res, open(out, "w"), indent=1)
