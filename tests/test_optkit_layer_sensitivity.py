import pytest

from tools.optkit.layer_sensitivity import plan_skip, rank_layers


def rows(deltas, base=0.03, variant="layer"):
    r = [{"variant": "base", "layers": [], "kl_mean": base}]
    r += [{"variant": variant, "layers": [i], "kl_mean": base + d} for i, d in enumerate(deltas)]
    return r


def test_rank_is_least_sensitive_first_with_ties_by_layer():
    assert rank_layers(rows([0.5, 0.01, 0.2, 0.01]))[0:2] == [(1, pytest.approx(0.01)), (3, pytest.approx(0.01))]


def test_plan_excludes_and_returns_layer_order():
    r = rows([0.5, 0.01, 0.2, 0.0, 0.3, 0.02])
    assert plan_skip(r, 2, exclude=(3,)) == [1, 5]
    assert plan_skip(r, 2) == [1, 3]
    with pytest.raises(ValueError):
        plan_skip(r, 6, exclude=(0,))


def test_variants_are_separate():
    r = rows([0.1, 0.2]) + rows([0.0, 0.0], variant="moe")[1:]
    assert plan_skip(r, 1, variant="moe") == [0] and plan_skip(r, 1, variant="layer") == [0]
    assert rank_layers(r, "moe")[0][1] == pytest.approx(0.0)


@pytest.fixture(scope="module")
def tiny_lm():
    import os
    import sys

    pytest.importorskip("mlx.core")
    if os.environ.get("OMLX_SRC"):
        sys.path.insert(0, os.environ["OMLX_SRC"])
    pytest.importorskip("omlx.patches.mlx_vlm_qwen4_exp_compat")
    from tools.qwen4_profile import tiny

    return tiny.build(layers=4)[0]


def _logits(lm, ids):
    import mlx.core as mx

    out = lm(mx.array([ids])).logits.astype(mx.float32)
    mx.eval(out)
    return out


def test_skip_is_identical_with_deferred_and_immediate_residual_writes(tiny_lm):
    # The first run crashed on the real model: layers pass a pending residual write to the next one.
    import mlx.core as mx
    import numpy as np

    from tools.optkit.layer_sensitivity import ablated

    from tools.optkit.layer_sensitivity import _modules

    hc = sys_modules_hc_fused()
    Skip = _modules()[0]
    seen, orig = [], Skip.__call__

    def spy(self, h, *a, **k):
        seen.append((bool(k.get("defer_write")), k.get("write") is not None))
        return orig(self, h, *a, **k)

    Skip.__call__ = spy
    ids = list(range(1, 33))
    base = np.array(_logits(tiny_lm, ids))
    got = {}
    for mode in ("deferred", "immediate"):
        hc._DISABLED = mode == "immediate"
        try:
            for li in (0, 2):
                with ablated(tiny_lm, li, "layer"):
                    got[mode, li] = np.array(_logits(tiny_lm, ids))
        finally:
            hc._DISABLED = False
    Skip.__call__ = orig
    # the deferred branch (pending write handed to the skipped layer) really ran, on the same inputs
    assert (True, True) in seen
    for li in (0, 2):
        assert np.allclose(got["deferred", li], got["immediate", li], atol=2e-2)
        assert not np.allclose(got["deferred", li], base, atol=2e-2)
    assert np.allclose(np.array(_logits(tiny_lm, ids)), base)  # restored
    # MoE-only variant: runs, differs from base, restores
    with ablated(tiny_lm, 1, "moe"):
        moe = np.array(_logits(tiny_lm, ids))
    assert not np.allclose(moe, base, atol=2e-2)
    assert np.allclose(np.array(_logits(tiny_lm, ids)), base)


def sys_modules_hc_fused():
    import importlib

    return importlib.import_module("mlx_vlm.models.qwen4_exp.hc_fused")


def test_loader_dispatch_covers_qwen35_and_refuses_others(tmp_path):
    import json

    import pytest

    from tools.optkit.layer_sensitivity import LOADERS, _load

    assert {"qwen4_moe", "qwen3_5", "qwen3_5_moe"} <= set(LOADERS)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))

    class A:
        model = str(tmp_path)
        cache = None

    with pytest.raises(SystemExit, match="layer_sensitivity supports"):
        _load(A)


def test_skip_plain_keeps_the_attention_module_the_model_loop_reads():
    import pytest

    pytest.importorskip("mlx")
    from tools.optkit.layer_sensitivity import _modules

    class Inner:
        is_linear, self_attn = False, object()

    Plain = _modules()[2]
    p = Plain(Inner())
    assert p.self_attn is Inner.self_attn and p(7, mask=None, cache=None) == 7
