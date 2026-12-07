"""Per-layer ablation KL of a Qwen4-style decoder, and the least-sensitive-layers plan.

    python -m tools.optkit.layer_sensitivity score --model DIR --cache KLCACHE --out JSONL [--seq-stride 8]
    python -m tools.optkit.layer_sensitivity arm   --model DIR --cache KLCACHE --out JSONL --skip 5,7,9
    python -m tools.optkit.layer_sensitivity plan  --table JSONL --n 6 [--exclude 0,3] [--variant layer]

One model load; a layer is replaced in place by an ablation module and restored afterwards.
Variants: `layer` skips the whole decoder layer (the residual stream passes through unchanged;
for a gated-delta-net layer its recurrent state is simply never updated, and nothing after it
sees it); `moe` zeroes only the MoE block's contribution and keeps attention or GDN.
KL is against the BF16 reference of tools/quant_kl on the same positions, so a row is directly
comparable with the published arms; the unmodified model is scored first, in the same process,
as the `base` row. Evidence: Observed.
"""

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np


def rank_layers(rows, variant="layer"):
    """[(layer, kl_mean - base)] ascending: the least sensitive first. Rows are score() output."""
    base = next(r["kl_mean"] for r in rows if r["variant"] == "base")
    out = [(r["layers"][0], r["kl_mean"] - base) for r in rows if r["variant"] == variant and len(r["layers"]) == 1]
    return sorted(out, key=lambda t: (t[1], t[0]))


def plan_skip(rows, n, exclude=(), variant="layer"):
    """The n least sensitive layers not in `exclude`, in layer order."""
    pick = [layer for layer, _ in rank_layers(rows, variant) if layer not in set(exclude)][:n]
    if len(pick) < n:
        raise ValueError(f"only {len(pick)} candidate layers for n={n}")
    return sorted(pick)


@functools.cache
def _modules():
    import mlx.core as mx
    import mlx.nn as nn

    class SkipLayer(nn.Module):
        """Pass the residual stream through. The model may defer each layer's residual write into the
        next layer (`write` in, `(stream, branch, gate)` out when `defer_write`), so a skipped layer
        applies any pending write and, if asked to defer, returns an all-zero write."""

        def __init__(self, inner, hc_count):
            super().__init__()
            self.inner, self.hc_count = inner, hc_count
            self.is_linear = inner.is_linear

        def __call__(self, hidden_states, input_ids, mask=None, cache=None, position_ids=None,
                     gdn_sink=None, target_verify=False, write=None, defer_write=False):
            if write is not None:
                write_fn = sys.modules[type(self.inner).__module__]._hc_write
                hidden_states = write_fn(hidden_states, *write)
            if not defer_write:
                return hidden_states
            lead = hidden_states.shape[:-1]
            width = hidden_states.shape[-1] // self.hc_count
            dt = hidden_states.dtype
            return hidden_states, mx.zeros((*lead, width), dt), mx.zeros((*lead, self.hc_count), dt)

    class ZeroMoE(nn.Module):
        def __call__(self, x):
            return mx.zeros_like(x)

    return SkipLayer, ZeroMoE


class ablated:
    """Context manager: replace layer `li` (variant `layer`) or its MoE block (`moe`) in `lm`, restore on exit."""

    def __init__(self, lm, li, variant):
        self.lm, self.li, self.variant = lm, li, variant

    def __enter__(self):
        Skip, Zero = _modules()
        layers = self.lm.model.layers
        self.orig = layers[self.li]
        if self.variant == "layer":
            layers[self.li] = Skip(self.orig, self.lm.model.args.hc_count)
        else:
            self.moe = self.orig.mlp
            self.orig.mlp = Zero()

    def __exit__(self, *exc):
        self.lm.model.layers[self.li] = self.orig
        if self.variant == "moe":
            self.orig.mlp = self.moe


def _score(lm, ref, idx, mx, kl):
    from tools.quant_kl.cli import _logit_stats

    tokens, cats = ref["tokens"], ref["cats"]
    cols = {"kl": [], "match": []}
    for i in idx:
        ids = mx.array(tokens[i : i + 1])
        logits = lm(ids).logits[:, :-1]
        st = _logit_stats(mx, logits, ids[:, 1:], gather=mx.array(ref["ref_ids"][i : i + 1]))
        mx.eval(st)
        cols["kl"].append(kl.topk_kl(ref["ref_logp"][i], np.array(st["logp"][0])))
        cols["match"].append(np.array(st["argmax"][0]) == ref["ref_ids"][i][:, 0])
        mx.clear_cache()
    allkl = np.concatenate(cols["kl"])
    return {"kl_mean": float(allkl.mean()), "kl_p99": float(np.percentile(allkl, 99)),
            "top1": float(np.concatenate(cols["match"]).mean()), "n_positions": int(len(allkl)),
            "kl_by_category": {c: float(np.concatenate([cols["kl"][j] for j, i in enumerate(idx) if cats[i] == c]).mean())
                               for c in sorted(set(cats[list(idx)]))}}


def _load(a):
    from tools.optkit.adapter import require_arch

    require_arch(a.model, {"qwen4_moe"}, "layer_sensitivity")
    import mlx.core as mx

    from tools.quant_kl import kl
    from tools.quant_kl.cli import _oq

    oq = _oq()
    ref = np.load(Path(a.cache) / "reference.npz")
    model_dir = Path(a.model)
    config = json.load(open(model_dir / "config.json"))
    from omlx.utils.model_loading import maybe_apply_pre_load_patches
    maybe_apply_pre_load_patches(str(model_dir), for_vlm=True)
    from mlx_vlm.utils import load_model
    from omlx.oqh import loading as oqh_loading

    oqh_loading.require_native(config)
    oqh_loading.install_load_hook()
    _, layer_cls = oq._streamed_text_args(model_dir, config)
    sys.modules[layer_cls.__module__].configure_ple_runtime(model_dir, mode="mmap")
    lm = load_model(model_dir, lazy=True, strict=False).language_model
    idx = list(range(0, len(ref["tokens"]), getattr(a, "seq_stride", 1)))
    return mx, kl, lm, ref, idx, model_dir.name


def score(a):
    mx, kl, lm, ref, idx, name = _load(a)
    layers = lm.model.layers
    base = {"model": name, "seq_stride": a.seq_stride}
    with open(a.out, "w") as f:
        def emit(variant, ls, t0):
            row = {**base, "variant": variant, "layers": ls, **_score(lm, ref, idx, mx, kl), "seconds": time.time() - t0}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(variant, ls, f"KL {row['kl_mean']:.5f}", flush=True)

        emit("base", [], time.time())
        for li in range(len(layers)):
            for variant in ("layer", "moe"):
                t0 = time.time()
                with ablated(lm, li, variant):
                    emit(variant, [li], t0)


def arm(a):
    """Score the unmodified model and each skip set (sets separated by `;`, layers by `,`)."""
    mx, kl, lm, ref, idx, name = _load(a)
    sets = [[int(x) for x in grp.split(",")] for grp in a.skip.split(";")]
    t0 = time.time()
    with open(a.out, "w") as f:
        for tag, ls in [("base", [])] + [("multi", g) for g in sets]:
            ctx = [ablated(lm, li, "layer") for li in ls]
            for c in ctx:
                c.__enter__()
            try:
                row = {"model": name, "seq_stride": a.seq_stride, "variant": tag, "layers": ls,
                       **_score(lm, ref, idx, mx, kl), "seconds": time.time() - t0}
            finally:
                for c in reversed(ctx):
                    c.__exit__(None, None, None)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(tag, ls, f"KL {row['kl_mean']:.5f}", flush=True)


def plan(a):
    rows = [json.loads(x) for x in open(a.table)]
    excl = [int(x) for x in a.exclude.split(",") if x]
    print(json.dumps(plan_skip(rows, a.n, excl, a.variant)))


def main():
    p = argparse.ArgumentParser(prog="layer_sensitivity")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("score", score), ("arm", arm)):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--cache", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--seq-stride", type=int, default=1)
        if name == "arm":
            s.add_argument("--skip", required=True)
        s.set_defaults(fn=fn)
    s = sub.add_parser("plan")
    s.add_argument("--table", required=True)
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--exclude", default="")
    s.add_argument("--variant", default="layer")
    s.set_defaults(fn=plan)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
