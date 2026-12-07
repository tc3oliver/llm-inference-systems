"""Functional similarity of routed experts: every expert applied to every token (dense), per layer.

    python -m tools.optkit.expert_function --model DIR --out JSONL

Captures each layer's MoE input on a natural-text mix (expert_stats.natural_corpus), runs all 256
experts on it and accumulates the Gram matrix of the experts' outputs over tokens and hidden
units. Output distance D_ij = |o_i - o_j|^2 / ((|o_i|^2 + |o_j|^2) / 2), reported as sqrt: 0 is
identical, 1.414 uncorrelated at equal norm. Not weighted by routing. Evidence: Observed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def output_distance(g):
    """[E, E] Gram of expert outputs -> sqrt of the relative squared distance (diagonal inf)."""
    d = np.diag(g)
    sq = d[:, None] + d[None, :] - 2 * g
    rel = np.sqrt(np.clip(sq, 0, None) / ((d[:, None] + d[None, :]) / 2))
    np.fill_diagonal(rel, np.inf)
    return rel


def layer_row(layer, g, tokens):
    nn = output_distance(g).min(axis=1)
    q = lambda a: {f"p{p}": float(np.percentile(a, p)) for p in (10, 50, 90)}
    return {"layer": layer, "tokens": tokens, "nn_distance": q(nn), "nn_min": float(nn.min()),
            "experts_below": {str(t): int((nn <= t).sum()) for t in (0.5, 0.8, 1.0)},
            "norm_sq_cv": float(np.std(np.diag(g)) / np.mean(np.diag(g)))}


def run(a):
    from tools.optkit.adapter import require_arch

    require_arch(a.model, {"qwen4_moe"}, "expert_function")
    import mlx.core as mx
    import mlx.nn as nn

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.optkit import expert_stats as es
    from tools.quant_kl.cli import _oq

    oq = _oq()
    model_dir = Path(a.model)
    config = json.load(open(model_dir / "config.json"))
    from mlx_lm.tokenizer_utils import load as load_tok

    tok = load_tok(model_dir, {"trust_remote_code": True})
    corpus = es.natural_corpus(tok, a.n_tokens, a.seq_len, a.seed)
    from omlx.utils.model_loading import maybe_apply_pre_load_patches
    maybe_apply_pre_load_patches(str(model_dir), for_vlm=True)
    from mlx_vlm.utils import load_model
    from omlx.oqh import loading as oqh_loading

    oqh_loading.require_native(config)
    oqh_loading.install_load_hook()
    _, layer_cls = oq._streamed_text_args(model_dir, config)
    sys.modules[layer_cls.__module__].configure_ple_runtime(model_dir, mode="mmap")
    lm = load_model(model_dir, lazy=True, strict=False).language_model

    class Tap(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner, self.x = inner, None

        def __call__(self, x):
            self.x = x
            return self.inner(x)

    layers = lm.model.layers
    taps = []
    for layer in layers:
        layer.mlp.gate = Tap(layer.mlp.gate)
        taps.append(layer.mlp.gate)
    e = config["text_config"]["num_experts"]
    grams = [np.zeros((e, e)) for _ in layers]
    tokens, t0 = 0, time.time()
    allx = mx.arange(e, dtype=mx.uint32)
    for si, (cat, ids) in enumerate(corpus):
        lm(mx.array([ids]))
        xs = [t.x for t in taps]
        mx.eval(xs)
        for li, (layer, x) in enumerate(zip(layers, xs)):
            for lo in range(0, x.shape[1], a.chunk):
                xc = x[:, lo : lo + a.chunk]
                inds = mx.broadcast_to(allx, (*xc.shape[:2], e))
                o = layer.mlp.switch_mlp(xc, inds).astype(mx.float32)  # [1, t, E, H]
                o = o.reshape(-1, e, o.shape[-1])
                g = mx.sum(o @ o.transpose(0, 2, 1), axis=0)
                mx.eval(g)
                grams[li] += np.array(g, dtype=np.float64)
        tokens += len(ids)
        for t in taps:
            t.x = None
        mx.clear_cache()
        print(f"seq {si + 1}/{len(corpus)} {time.time() - t0:.0f}s", flush=True)
    with open(a.out, "w") as f:
        for li, g in enumerate(grams):
            f.write(json.dumps({"model": model_dir.name, "seed": a.seed, **layer_row(li, g, tokens)}) + "\n")
    print(f"wrote {a.out}")


def main():
    p = argparse.ArgumentParser(prog="expert_function")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-tokens", type=int, default=4096)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
