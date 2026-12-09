import pytest

torch = pytest.importorskip("torch")

from tools.quant_kl import fakequant as fq


def test_block_fp8_shape_dtype_and_error():
    w = torch.randn(256, 384, dtype=torch.bfloat16)
    q = fq.block_fp8(w)
    assert q.shape == w.shape and q.dtype == w.dtype
    rel = ((q.float() - w.float()).norm() / w.float().norm()).item()
    assert 0 < rel < 0.05


def test_block_fp8_pads_non_multiples_and_is_idempotent():
    w = torch.randn(130, 200)
    q = fq.block_fp8(w)
    assert q.shape == w.shape
    assert torch.allclose(fq.block_fp8(q), q, atol=1e-6)


def test_channel_fp8_zero_row_stays_zero():
    w = torch.randn(8, 64)
    w[3] = 0
    assert (fq.channel_fp8(w)[3] == 0).all()


def test_int4_group_has_at_most_16_levels_per_group():
    w = torch.randn(4, 64)
    q = fq.int4_group(w, 32).reshape(4, 2, 32)
    assert all(len(torch.unique(q[i, j])) <= 16 for i in range(4) for j in range(2))
    assert torch.allclose(fq.int4_group(w, 32).reshape(4, 64).amax(-1), w.amax(-1), atol=1e-5)


def test_mxfp4_values_on_scaled_e2m1_grid():
    w = torch.randn(2, 64)
    q = fq.mxfp4(w).reshape(2, 2, 32)
    x = w.reshape(2, 2, 32)
    scale = torch.exp2(torch.floor(torch.log2(x.abs().amax(-1, keepdim=True))) - 2)
    grid = torch.tensor(fq.E2M1)
    on = (q.abs() / scale).unsqueeze(-1).sub(grid).abs().amin(-1)
    assert on.max().item() < 1e-5


def test_group_rejects_bad_last_dim():
    with pytest.raises(ValueError):
        fq.int4_group(torch.randn(2, 33))


def test_rel_noise_is_deterministic_and_small():
    w = torch.randn(64, 64)
    a, b = fq.rel_noise(w), fq.rel_noise(w)
    assert torch.equal(a, b)
    assert ((a - w).abs() / w.abs().clamp_min(1e-6)).median().item() < 0.01
