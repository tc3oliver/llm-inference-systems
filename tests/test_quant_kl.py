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


def test_full_kl_equals_direct_and_bounds_topk():
    rng = np.random.default_rng(3)
    p, q = _logsoftmax(rng.normal(size=(30, 200))), _logsoftmax(rng.normal(size=(30, 200)))
    direct = np.array([sum(np.exp(pi) * (pi - qi) for pi, qi in zip(pr, qr)) for pr, qr in zip(p, q)])
    assert np.allclose(kl.full_kl(p, q), direct, atol=1e-12)
    ids, top_p = _topk(p, 8)
    bound = kl.topk_kl(top_p, np.take_along_axis(q, ids, axis=-1))
    assert np.all(kl.full_kl(p, q) >= bound - 1e-9) and np.allclose(kl.full_kl(p, p), 0.0)


def test_mlx_full_kl_matches_numpy():
    import pytest

    mx = pytest.importorskip("mlx.core")
    from tools.quant_kl import cli

    rng = np.random.default_rng(4)
    h, head = rng.normal(size=(5, 16)).astype(np.float32), rng.normal(size=(50, 16)).astype(np.float32)
    cand = rng.normal(size=(5, 50)).astype(np.float32)
    got = cli._full_kl_seq(mx, mx.array(h), mx.array(head), mx.array(cand), chunk=2)
    want = kl.full_kl(_logsoftmax(h @ head.T), _logsoftmax(cand))
    assert np.allclose(got, want, atol=1e-4)


def _shard(path, lo, hi, kind="full"):
    n = hi - lo
    np.savez(path, seq_range=np.array([lo, hi]), kl=np.arange(lo, hi, dtype=float), kl_topk=np.zeros(n),
             top1=np.ones(n), cats=np.array(["a"] * n), kl_kind=np.array(kind))


def test_merge_tiles_and_rejects_gaps(tmp_path):
    import argparse

    import pytest

    from tools.quant_kl import cli

    _shard(tmp_path / "b.npz", 3, 5), _shard(tmp_path / "a.npz", 0, 3)
    cli.merge(argparse.Namespace(parts=[str(tmp_path / "b.npz"), str(tmp_path / "a.npz")], out=str(tmp_path / "m.npz"), expect=5))
    assert list(np.load(tmp_path / "m.npz")["kl"]) == [0, 1, 2, 3, 4]
    _shard(tmp_path / "c.npz", 6, 8)
    with pytest.raises(SystemExit):
        cli.merge(argparse.Namespace(parts=[str(tmp_path / "a.npz"), str(tmp_path / "c.npz")], out=str(tmp_path / "x.npz"), expect=None))
    _shard(tmp_path / "d.npz", 3, 5, kind="topk64+tail")
    with pytest.raises(SystemExit):
        cli.merge(argparse.Namespace(parts=[str(tmp_path / "a.npz"), str(tmp_path / "d.npz")], out=str(tmp_path / "x.npz"), expect=None))


def test_final_guard_refuses_second_scoring(tmp_path, monkeypatch):
    import argparse

    import pytest

    from tools.quant_kl import cli

    monkeypatch.setattr(cli, "LEDGER", tmp_path / "ledger.jsonl")
    a = argparse.Namespace(range=None)
    cli._final_guard(a, "m1")
    cli._final_record(a, "m1")
    with pytest.raises(SystemExit):
        cli._final_guard(a, "m1")
    cli._final_guard(a, "m2")
