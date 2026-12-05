"""Per-layer expert similarity of the BF16 reference, CPU only (numpy; scipy for alignment).

    python -m tools.optkit.expert_similarity --source DIR --coact NPZ --out JSONL

For every layer: the 256x256 cosine of the flattened gate/up/down weights (raw and with the
layer's mean expert removed), the relative distance to each expert's nearest neighbour, the
cosine of the experts' co-selection vectors from the expert-stats run, and, on sampled layers,
the weight cosine of sampled pairs after the best permutation of the intermediate neurons.
Weights are read from the BF16 safetensors by mmap, one layer at a time. Evidence: Observed.
"""

import argparse
import json
import mmap
import re
import struct
from pathlib import Path

import numpy as np

THRESHOLDS = (0.3, 0.5, 0.8)


def bf16_to_f32(u16):
    return (np.asarray(u16, np.uint32) << 16).view(np.float32)


def gram(x):
    """[E, D] -> [E, E] inner products, float64 accumulation over float32 blocks."""
    return (x @ x.T).astype(np.float64)


def cosine_from_gram(g):
    d = np.sqrt(np.clip(np.diag(g), 1e-30, None))
    return g / d[:, None] / d[None, :]


def center_gram(g):
    """Gram of the rows after subtracting their mean row: H G H."""
    r = g.mean(axis=1)
    return g - r[:, None] - r[None, :] + g.mean()


def nearest_stats(c):
    """Offdiagonal cosine summary: each expert's best partner, and pair counts above thresholds."""
    e = len(c)
    off = c.copy()
    np.fill_diagonal(off, -np.inf)
    nn = off.max(axis=1)
    iu = np.triu_indices(e, 1)
    pairs = c[iu]
    q = lambda a: {f"p{p}": float(np.percentile(a, p)) for p in (10, 50, 90)}
    return {"nn": q(nn), "nn_max": float(nn.max()), "pair_mean": float(pairs.mean()),
            "pair_std": float(pairs.std()),
            "pairs_above": {str(t): int((pairs > t).sum()) for t in THRESHOLDS}}


def relative_nn_distance(g):
    """Per expert, min over partners of ||Wi-Wj|| / sqrt((||Wi||^2+||Wj||^2)/2); 1.414 means orthogonal."""
    d = np.diag(g)
    sq = d[:, None] + d[None, :] - 2 * g
    rel = np.sqrt(np.clip(sq, 0, None) / ((d[:, None] + d[None, :]) / 2))
    np.fill_diagonal(rel, np.inf)
    return rel.min(axis=1)


def coact_cosine(co):
    """Cosine of the experts' selection indicator vectors from co-selection counts (diagonal = counts)."""
    c = np.diag(co).astype(np.float64)
    den = np.sqrt(np.outer(c, c))
    out = np.divide(co, den, out=np.zeros(co.shape), where=den > 0)
    np.fill_diagonal(out, 1.0)
    return out


def pair_corr(a, b):
    iu = np.triu_indices(len(a), 1)
    return float(np.corrcoef(a[iu], b[iu])[0, 1])


def aligned_cosine(a, b):
    """Weight cosine of two experts after matching b's intermediate neurons to a's (Hungarian).

    a, b: [I, F] neuron feature rows (gate row | up row | down column of each neuron)."""
    from scipy.optimize import linear_sum_assignment

    sim = a @ b.T
    i, j = linear_sum_assignment(sim, maximize=True)
    return float(sim[i, j].sum() / np.linalg.norm(a) / np.linalg.norm(b))


def neuron_features(gu, dn):
    """gu [2I, H] (gate rows then up rows), dn [H, I] -> [I, 3H]."""
    i = dn.shape[1]
    return np.concatenate([gu[:i], gu[i:], dn.T], axis=1)


class Shards:
    """Lazy mmap'd access to BF16 tensors by name."""

    def __init__(self, src):
        self.src = Path(src)
        self.map = json.load(open(self.src / "model.safetensors.index.json"))["weight_map"]
        self.open = {}

    def get(self, name):
        f = self.map[name]
        if f not in self.open:
            fh = open(self.src / f, "rb")
            n = struct.unpack("<Q", fh.read(8))[0]
            self.open[f] = (json.loads(fh.read(n)), mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ), 8 + n)
        hdr, mm, base = self.open[f]
        h = hdr[name]
        if h["dtype"] != "BF16":
            raise SystemExit(f"{name} is {h['dtype']}, expected BF16")
        a, b = h["data_offsets"]
        return np.frombuffer(mm, np.uint16, (b - a) // 2, base + a).reshape(h["shape"])


def run(a):
    src = Shards(a.source)
    co = np.load(a.coact)["co"]
    layers = sorted({int(m.group(1)) for k in src.map if (m := re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.gate_up_proj$", k))})
    rng = np.random.default_rng(a.seed)
    out = open(a.out, "w")
    for li in layers:
        p = f"model.language_model.layers.{li}.mlp.experts."
        gu_raw, dn_raw = src.get(p + "gate_up_proj"), src.get(p + "down_proj")
        e = gu_raw.shape[0]
        g = np.zeros((e, e))
        gx = bf16_to_f32(gu_raw).reshape(e, -1)
        g += gram(gx)
        del gx
        dx = bf16_to_f32(dn_raw).reshape(e, -1)
        g += gram(dx)
        del dx
        cos, cosc = cosine_from_gram(g), cosine_from_gram(center_gram(g))
        cc = coact_cosine(co[li])
        row = {"layer": li, "n_experts": e, "raw": nearest_stats(cos), "centered": nearest_stats(cosc),
               "nn_rel_distance": {f"p{q}": float(np.percentile(relative_nn_distance(g), q)) for q in (10, 50, 90)},
               "coact": nearest_stats(cc), "corr_weight_coact": pair_corr(cosc, cc)}
        if li in a.align_layers:
            iu = np.triu_indices(e, 1)
            top = np.argsort(-cc[iu])[: a.pairs // 2]
            rnd = rng.choice(len(iu[0]), a.pairs // 2, replace=False)
            res = []
            for k, kind in [(k, "coact_top") for k in top] + [(k, "random") for k in rnd]:
                i, j = int(iu[0][k]), int(iu[1][k])
                fa = neuron_features(bf16_to_f32(gu_raw[i]), bf16_to_f32(dn_raw[i]))
                fb = neuron_features(bf16_to_f32(gu_raw[j]), bf16_to_f32(dn_raw[j]))
                res.append({"i": i, "j": j, "kind": kind, "cos": float(cos[i, j]),
                            "aligned_cos": aligned_cosine(fa, fb)})
            row["aligned_pairs"] = res
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"layer {li} nn p50 {row['raw']['nn']['p50']:.3f} centered {row['centered']['nn']['p50']:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser(prog="expert_similarity")
    p.add_argument("--source", required=True)
    p.add_argument("--coact", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--align-layers", type=int, nargs="*", default=[0, 10, 20, 30, 39])
    run(p.parse_args())


if __name__ == "__main__":
    main()
