"""Write the calibration mix manifest (row positions and source rows only, no text).

Usage: make_cal_mix.py CALIBRATION_NPZ OUT.json

Fixed sizes: 1,024 imatrix rows and 240 refine rows, as the quantizer uses. A quarter of each is replaced (positions drawn with a fixed seed) by rows of
the calibration split (evals): imatrix 256 = 128 Traditional Chinese + 32 each of code, English, reasoning, tool calling; refine 60 = 30
Traditional Chinese + 8 code, 8 English, 7 reasoning, 7 tool calling. The two sets use disjoint source rows (first rows of each category in file order
for the imatrix, the next ones for refine).
"""
import json, sys
import numpy as np

SEED = 20261211
cal = np.load(sys.argv[1])
cats = cal["cats"].tolist()
names = sorted(set(cats))
rows = {c: [i for i, x in enumerate(cats) if x == c] for c in names}
tc = "zh_tw"
others = [c for c in names if c != tc]
rng = np.random.default_rng(SEED)


def pick(total, n_tc, per_other, start):
    spec = [(tc, n_tc)] + list(zip(others, per_other))
    src, used = [], {}
    for c, n in spec:
        a = start.get(c, 0)
        src += [{"category": c, "row": rows[c][a + k]} for k in range(n)]
        used[c] = a + n
    pos = sorted(rng.choice(total, size=len(src), replace=False).tolist())
    order = rng.permutation(len(src)).tolist()
    return {"positions": pos, "source": [src[i] for i in order]}, used


imx, used = pick(1024, 128, [32] * len(others), {})
ref, _ = pick(240, 30, [8, 8, 7, 7], used)
out = {"seed": SEED, "categories": names, "traditional_chinese": tc, "imatrix": imx, "refine": ref,
       "counts": {"imatrix_replaced": len(imx["positions"]), "refine_replaced": len(ref["positions"])}}
json.dump(out, open(sys.argv[2], "w"))
print(names, out["counts"])
