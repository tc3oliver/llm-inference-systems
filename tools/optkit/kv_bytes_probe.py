"""Stored bytes of one Qwen4 QSA full-attention cache layer, float vs affine-quantized, from the runtime's own classes.

    OMLX_SRC=<oMLX checkout> uv run python -m tools.optkit.kv_bytes_probe --tokens 32768 [--bits 4 8]

Builds QSAKVCache with random K/V of the real shape (2 KV heads, head_dim 256, bf16) and indexer keys (dim 128, bf16),
calls the cache's own to_quantized, and sums `nbytes` (K/V plus indexer state, as the runtime counts it). CPU only, no
model, no server. It measures the cache classes' storage, not a served request: it says nothing about whether the
scheduler converts the layers. The random values only fix the shapes; position ids are assumed (1, N) int32.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

HEADS, HEAD_DIM, INDEX_DIM, FULL_ATTENTION_LAYERS = 2, 256, 128, 10


def layer_bytes(tokens: int, bits: list[int], language, mx) -> dict:
    cache = language.QSAKVCache()
    k = mx.random.normal((1, HEADS, tokens, HEAD_DIM)).astype(mx.bfloat16)
    v = mx.random.normal((1, HEADS, tokens, HEAD_DIM)).astype(mx.bfloat16)
    cache.update_and_fetch(k, v)
    cache.index_keys = mx.random.normal((1, tokens, INDEX_DIM)).astype(mx.bfloat16)
    cache.index_position_ids = mx.arange(tokens, dtype=mx.int32)[None]
    mx.eval(cache.keys, cache.values, cache.index_keys, cache.index_position_ids)
    out = {"float": {"total": cache.nbytes, "indexer": cache.indexer_nbytes}}
    for b in bits:
        q = cache.to_quantized(group_size=64, bits=b)
        mx.eval(q.keys, q.values) if not isinstance(q.keys, tuple) else mx.eval(*q.keys, *q.values)
        out[f"affine{b}"] = {"total": q.nbytes, "indexer": q.indexer_nbytes, "type": type(q).__name__}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tools.optkit.kv_bytes_probe", description=__doc__)
    p.add_argument("--tokens", type=int, nargs="+", default=[32768])
    p.add_argument("--bits", type=int, nargs="+", default=[4, 8])
    a = p.parse_args(argv)
    if os.environ.get("OMLX_SRC"):
        sys.path.insert(0, os.environ["OMLX_SRC"])
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    for n in a.tokens:
        row = layer_bytes(n, a.bits, language, mx)
        base = row["float"]["total"]
        for name, r in row.items():
            r["per_layer_bytes"] = r.pop("total")
            r["all_10_layers_bytes"] = r["per_layer_bytes"] * FULL_ATTENTION_LAYERS
            r["fraction_of_float"] = round(r["per_layer_bytes"] / base, 4)
        print(json.dumps({"tokens": n, **row}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
