import numpy as np

from tools.quant_kl import kl


def _logsoftmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def _topk(lp, k):
    ids = np.argsort(-lp, axis=-1)[..., :k]
    return ids, np.take_along_axis(lp, ids, axis=-1)


def test_identical_is_zero():
    lp = _logsoftmax(np.random.default_rng(0).normal(size=(5, 100)))
    _, top = _topk(lp, 16)
    assert np.allclose(kl.topk_kl(top, top), 0.0)


def test_full_support_matches_exact_kl():
    rng = np.random.default_rng(1)
    p, q = _logsoftmax(rng.normal(size=(4, 20))), _logsoftmax(rng.normal(size=(4, 20)))
    exact = (np.exp(p) * (p - q)).sum(-1)
    ids, top_p = _topk(p, 20)
    got = kl.topk_kl(top_p, np.take_along_axis(q, ids, axis=-1))
    assert np.allclose(got, exact, atol=1e-6)


def test_topk_is_lower_bound_with_tail():
    rng = np.random.default_rng(2)
    p, q = _logsoftmax(rng.normal(size=(50, 500))), _logsoftmax(rng.normal(size=(50, 500)))
    exact = (np.exp(p) * (p - q)).sum(-1)
    ids, top_p = _topk(p, 32)
    got = kl.topk_kl(top_p, np.take_along_axis(q, ids, axis=-1))
    assert np.all(got <= exact + 1e-9) and np.all(got >= 0) and got.mean() > 0


def test_tail_floor_when_topk_holds_all_mass():
    top = np.log(np.array([[0.5, 0.5]]))
    assert np.isfinite(kl.tail_logmass(top)).all()
    assert np.allclose(kl.topk_kl(top, top), 0.0)


def test_summarize():
    s = kl.summarize([0.0, 0.1, 0.2], [True, True, False], [1.0] * 3, [2.0] * 3)
    assert abs(s["kl_mean"] - 0.1) < 1e-12 and abs(s["top1_agreement"] - 2 / 3) < 1e-12
    assert abs(s["ppl_ref"] - np.e) < 1e-9 and abs(s["ppl_cand"] - np.e**2) < 1e-9
