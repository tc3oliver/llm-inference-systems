"""REAP expert saliency and a Super Experts scan, per layer, on a seeded calibration mix.

`SaliencyStats` is pure numpy: feed it, per layer, the router logits [tokens, experts], the
chosen expert indices [tokens, k] and each pick's expert-output norm and max |activation|
[tokens, k]. `run` loads a checkpoint under MLX (as expert_stats does), taps each layer's
router and `switch_mlp`, and writes one JSONL row per layer. `plan` turns those rows into
a per-layer prune list. Only counts and sums are written, never text.

REAP saliency of expert j (Lasby et al., 2510.13999): the mean, over the calibration tokens
that route to j, of router_weight * ||expert_j(x)||_2. Evidence: Observed (what the router and
experts did on this mix, on this checkpoint). Which experts a pruned model can lose is Not
established by this file.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class SaliencyStats:
    """Accumulates saliency sums for one layer."""

    def __init__(self, n_experts, norm_topk_prob):
        self.E, self.norm = n_experts, norm_topk_prob
        self.count = np.zeros(n_experts, np.int64)
        self.w = np.zeros(n_experts)  # sum of router weights
        self.wn = np.zeros(n_experts)  # sum of router weight * output norm
        self.n = np.zeros(n_experts)  # sum of output norms
        self.max_abs = np.zeros(n_experts)  # largest |output activation| seen
        self.tokens = 0

    def update(self, logits, inds, out_norm, out_max):
        """logits [T,E]; inds, out_norm, out_max [T,k]. Router weights as the block computes them."""
        p = _softmax(np.asarray(logits, np.float64).reshape(-1, self.E))
        inds = np.asarray(inds).reshape(len(p), -1)
        w = np.take_along_axis(p, inds, axis=-1)
        if self.norm:
            w = w / w.sum(axis=-1, keepdims=True)
        nrm = np.asarray(out_norm, np.float64).reshape(inds.shape)
        mx = np.asarray(out_max, np.float64).reshape(inds.shape)
        i = inds.ravel()
        np.add.at(self.count, i, 1)
        np.add.at(self.w, i, w.ravel())
        np.add.at(self.wn, i, (w * nrm).ravel())
        np.add.at(self.n, i, nrm.ravel())
        np.maximum.at(self.max_abs, i, mx.ravel())
        self.tokens += len(p)

    def summary(self):
        c = np.maximum(self.count, 1)
        sal = np.where(self.count > 0, self.wn / c, 0.0)  # an expert never routed to scores 0
        return {
            "tokens": self.tokens,
            "count": self.count.tolist(),
            "weight_sum": self.w.tolist(),
            "saliency": sal.tolist(),
            "norm_mean": np.where(self.count > 0, self.n / c, 0.0).tolist(),
            "max_abs": self.max_abs.tolist(),
        }


def super_experts(max_abs):
    """[L,E] bool. Su et al. (2507.23279, Eq. 6): a_{l,e}, the largest output magnitude of expert e's
    down_proj over the calibration tokens, exceeds the 99.5th percentile of a over all (layer, expert)
    pairs and exceeds a tenth of the global maximum. The paper also restricts to layers where a
    massive-activation pattern is detected; that restriction is not applied here, which can only
    flag more experts, so it protects more."""
    a = np.asarray(max_abs, np.float64)
    return (a > np.percentile(a, 99.5)) & (a > a.max() / 10)


def prune_plan(saliency, protect, frac):
    """Per layer, the int(frac * E) lowest-saliency experts that are not protected, as sorted lists.

    Ties break toward the lower expert index. Raises when protection leaves too few to prune."""
    sal = np.asarray(saliency, np.float64)
    n_layers, e = sal.shape
    n = int(frac * e)
    out = []
    for li in range(n_layers):
        free = np.flatnonzero(~np.asarray(protect)[li])
        if len(free) < n:
            raise ValueError(f"layer {li}: {len(free)} unprotected experts, {n} to prune")
        order = free[np.lexsort((free, sal[li, free]))]
        out.append(sorted(int(x) for x in order[:n]))
    return out


def norm_topk(text_config):
    """qwen4_exp defaults norm_topk_prob to True when config.json omits it (mlx_vlm and transformers
    configs agree), so the block combines the renormalized top-k weights, not raw softmax."""
    return bool(text_config.get("norm_topk_prob", True))


def run(a):
    from tools.optkit.adapter import require_arch

    require_arch(a.model, {"qwen4_moe"}, "expert_saliency")
    import mlx.core as mx
    import mlx.nn as nn

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.optkit import expert_stats as es
    from tools.quant_kl.cli import _oq

    oq = _oq()
    model_dir = Path(a.model)
    config = json.load(open(model_dir / "config.json"))
    tc = config["text_config"]
    from mlx_lm.tokenizer_utils import load as load_tok

    tok = load_tok(model_dir, {"trust_remote_code": True})
    make = es.natural_corpus if a.corpus == "natural" else es.build_corpus
    corpus = make(tok, a.n_tokens, a.seq_len, a.seed)

    from omlx.utils.model_loading import maybe_apply_pre_load_patches
    maybe_apply_pre_load_patches(str(model_dir), for_vlm=True)
    from mlx_vlm.utils import load_model
    from omlx.oqh import loading as oqh_loading

    oqh_loading.require_native(config)
    oqh_loading.install_load_hook()
    _, layer_cls = oq._streamed_text_args(model_dir, config)
    sys.modules[layer_cls.__module__].configure_ple_runtime(model_dir, mode=a.ple_mode)
    lm = load_model(model_dir, lazy=True, strict=False).language_model

    class GateTap(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner, self.out = inner, None

        def __call__(self, x):
            self.out = self.inner(x)
            return self.out

    class ExpertTap(nn.Module):
        """switch_mlp(x, inds) -> [..., k, H]: keep per-pick output norm and max |activation|."""

        def __init__(self, inner):
            super().__init__()
            self.inner, self.inds, self.norm, self.max = inner, None, None, None

        def __call__(self, x, inds, *rest, **kw):
            y = self.inner(x, inds, *rest, **kw)
            f = y.astype(mx.float32)
            self.inds, self.norm = inds, mx.sqrt((f * f).sum(-1))
            self.max = mx.abs(f).max(-1)
            return y

    E, k, norm = tc["num_experts"], tc["num_experts_per_tok"], norm_topk(tc)
    gates, exps = [], []
    for layer in lm.model.layers:
        layer.mlp.gate = GateTap(layer.mlp.gate)
        layer.mlp.switch_mlp = ExpertTap(layer.mlp.switch_mlp)
        gates.append(layer.mlp.gate)
        exps.append(layer.mlp.switch_mlp)
    st = [SaliencyStats(E, norm) for _ in gates]

    t0 = time.time()
    for i, (_cat, ids) in enumerate(corpus):
        lm(mx.array([ids]))
        if any(g.out is None or e.norm is None for g, e in zip(gates, exps)):
            sys.exit("a layer's router or switch_mlp was not called: bypassed by a fused path")
        mx.eval([g.out for g in gates] + [e.inds for e in exps] + [e.norm for e in exps] + [e.max for e in exps])
        for s, g, e in zip(st, gates, exps):
            if e.norm.shape[-1] != k:
                sys.exit(f"switch_mlp returned {e.norm.shape[-1]} picks, config says {k}")
            s.update(np.array(g.out.astype(mx.float32)), np.array(e.inds), np.array(e.norm), np.array(e.max))
            g.out = e.norm = None
        mx.clear_cache()
        if i % 4 == 0:
            print(f"seq {i + 1}/{len(corpus)} {time.time() - t0:.0f}s", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model": model_dir.name, "seed": a.seed, "seq_len": a.seq_len, "corpus": a.corpus,
            "n_experts": E, "top_k": k, "norm_topk_prob": norm, "seconds": time.time() - t0}
    with open(out, "a") as f:
        for li, s in enumerate(st):
            f.write(json.dumps({**meta, "layer": li, **s.summary()}) + "\n")
    print(f"wrote {out}")


def plan(a):
    rows = [json.loads(line) for line in open(a.scores)]
    rows.sort(key=lambda r: r["layer"])
    sal = np.array([r["saliency"] for r in rows])
    cnt = np.array([r["count"] for r in rows])
    sup = super_experts([r["max_abs"] for r in rows])
    lists = prune_plan(sal, sup, a.frac)
    res = {"frac": a.frac, "super_experts": [[int(x) for x in np.flatnonzero(s)] for s in sup],
           "prune": lists, "dead_pruned": int(sum(cnt[li, j] == 0 for li, l in enumerate(lists) for j in l))}
    Path(a.out).write_text(json.dumps(res))
    print(f"super experts: {int(sup.sum())}; pruned per layer: {len(lists[0])}; "
          f"never-routed among pruned: {res['dead_pruned']}")


def main():
    p = argparse.ArgumentParser(prog="expert_saliency")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--n-tokens", type=int, default=65536)
    r.add_argument("--seq-len", type=int, default=2048)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--corpus", choices=("synthetic", "natural"), default="natural")
    r.add_argument("--ple-mode", default="mmap")
    r.set_defaults(fn=run)
    q = sub.add_parser("plan")
    q.add_argument("--scores", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--frac", type=float, default=0.25)
    q.set_defaults(fn=plan)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
