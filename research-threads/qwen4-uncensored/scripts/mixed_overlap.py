"""Token-window overlap between the KL scoring corpus and the quantizer's calibration texts.

    python -I mixed_overlap.py MODEL_DIR CALIB_JSON [CALIB_JSON ...] --ref REFERENCE_NPZ [--ref ...] [--window 32]

Tokenizes every calibration text with the model's tokenizer, collects all `window`-token windows (stride 1), and counts how many
windows of each scoring sequence occur in that set. Prints per-reference and per-category counts. Sequences with any shared window are listed.
Reads texts and token ids only; writes nothing.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from mlx_lm.tokenizer_utils import load as load_tok

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("calib", nargs="+")
p.add_argument("--ref", action="append", required=True)
p.add_argument("--window", type=int, default=32)
a = p.parse_args()
tok = load_tok(Path(a.model), {"trust_remote_code": True})
W = a.window
seen = set()
n_tok = 0
for f in a.calib:
    for texts in json.load(open(f)).values():
        for t in texts:
            ids = tok.encode(t)
            n_tok += len(ids)
            seen.update(hash(tuple(ids[i:i + W])) for i in range(len(ids) - W + 1))
print(f"calibration: {n_tok} tokens, {len(seen)} distinct {W}-token windows")
for r in a.ref:
    z = np.load(r)
    tokens, cats = z["tokens"], z["cats"]
    per = Counter(); tot = Counter(); bad = []
    for s, c in zip(tokens, cats):
        ids = [int(x) for x in s]
        hit = sum(hash(tuple(ids[i:i + W])) in seen for i in range(len(ids) - W + 1))
        per[str(c)] += hit; tot[str(c)] += len(ids) - W + 1
        if hit: bad.append((str(c), hit))
    print(r.split("/")[-2], {c: f"{per[c]}/{tot[c]}" for c in tot}, "sequences with any shared window:", len(bad))
