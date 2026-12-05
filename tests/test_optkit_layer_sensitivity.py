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


def test_skip_modules_pass_the_stream_through():
    mx = pytest.importorskip("mlx.core")
    from tools.optkit.layer_sensitivity import _modules

    Skip, Zero = _modules()

    x = mx.ones((1, 3, 8))
    assert Skip.__call__(Skip.__new__(Skip), x, 1, mask=None) is x
    assert float(mx.sum(Zero()(x))) == 0.0
