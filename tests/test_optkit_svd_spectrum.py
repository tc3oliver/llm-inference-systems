import numpy as np

from tools.optkit.svd_spectrum import (
    factor_bytes, gram_chunked, quant_bytes, rank_for_error, rtn_error, spectrum_sq, tensor_row,
)


def _bf16(x):
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def test_spectrum_matches_svd_tall_and_wide():
    rng = np.random.default_rng(0)
    for shape in ((40, 12), (12, 40)):
        w = rng.normal(size=shape).astype(np.float32)
        wb = _bf16(w)
        x = (wb.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        assert np.allclose(spectrum_sq(gram_chunked(wb, chunk=16)), np.linalg.svd(x, compute_uv=False) ** 2)


def test_rank_for_error_and_low_rank_matrix():
    s2 = np.array([100.0, 10.0, 1.0, 0.1])
    assert rank_for_error(s2, 0.1) == 1 and rank_for_error(s2, 0.001) == 3 and rank_for_error(s2, 0) == 4
    rng = np.random.default_rng(1)
    w = rng.normal(size=(64, 3)) @ rng.normal(size=(3, 128))
    row = tensor_row("t", "x", _bf16(w), group=64)
    assert row["rank_for_energy"]["0.99"] <= 3 and row["stable_rank"] < 3


def test_rtn_error_falls_with_bits_and_bytes():
    rng = np.random.default_rng(2)
    wb = _bf16(rng.normal(size=(32, 128)))
    e = [rtn_error(wb, b, 64) for b in (8, 4, 3, 2)]
    assert e == sorted(e)
    assert quant_bytes(10, 64, 4, 64) == 10 * 64 * 0.5 + 10 * 4
    # a full-rank factorization costs more than the matrix itself at the same bits
    assert factor_bytes(64, 64, 64, 4, 64) > quant_bytes(64, 64, 4, 64)
