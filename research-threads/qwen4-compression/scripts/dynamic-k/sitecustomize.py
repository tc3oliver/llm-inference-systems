"""Dynamic-k arm for topk-reduction.md: zero every routed pick whose combine weight (after the block's own top-k normalization) is below TOPK_TAU, without renormalizing.

Wraps the mlx-vlm Qwen3.5-MoE block's call for prefill-shaped input (more than one row per
sequence); one-row decode and short windows keep whatever call was installed before. The picked
experts are still gathered, so this changes quality only, never speed. Counts of kept picks go to
TOPK_STATS_OUT (JSON) at exit. Active only when this directory is on PYTHONPATH.
"""
import atexit
import importlib.abc
import importlib.util
import json
import os
import sys

_TARGET = "mlx_vlm.models.qwen3_5_moe.language"
_TAU = float(os.environ["TOPK_TAU"])
_STATS = {}  # block order -> [kept picks, total picks]
_ORDER = {}


def _install(mod):
    import mlx.core as mx

    cls = mod.Qwen3_5MoeSparseMoeBlock
    prev = cls.__call__

    def call(self, x):
        if x.ndim < 3 or x.shape[1] <= 1:
            return prev(self, x)
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:  # the weight the block multiplies by, as in the original call
            scores = scores / scores.sum(axis=-1, keepdims=True)
        keep = scores >= _TAU
        kept = int(keep.sum().item())
        s = _STATS.setdefault(_ORDER.setdefault(id(self), len(_ORDER)), [0, 0])
        s[0] += kept
        s[1] += int(keep.size)
        scores = mx.where(keep, scores, 0)
        y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
        shared_y = self._shared_expert_scale(x) * self.shared_expert(x)
        return y + shared_y

    cls.__call__ = call
    print(f"dynamic-k: tau={_TAU}", file=sys.stderr, flush=True)


@atexit.register
def _dump():
    out = os.environ.get("TOPK_STATS_OUT")
    if out and _STATS:
        layers = [_STATS[i] for i in sorted(_STATS)]
        total = [sum(a for a, _ in layers), sum(b for _, b in layers)]
        json.dump({"tau": _TAU, "mean_k_per_layer": [8 * a / b for a, b in layers],
                   "mean_k": 8 * total[0] / total[1], "picks": total}, open(out, "w"))


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        sys.meta_path.insert(0, self)
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            _install(module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Hook())
