"""Fake quantization in torch: quantize, then dequantize back to the input dtype.

Each function returns a tensor of the same shape and dtype as its input whose values
lie on the target format's grid. Scales are computed in float32. Block and group
sizes act on the last two (block) or last (group) dimensions.

  block_fp8      128x128 blocks, scale = amax/448, clamp, cast to float8_e4m3fn
                 (what hf-scout's FP8-trunk arm stores, round to nearest)
  channel_fp8    one scale per output row (all dims but the last), same cast
  int4_group     asymmetric min/max RTN, groups of g along the last dim, 16 levels
  mxfp4          OCP MX: groups of 32 along the last dim, E8M0 power-of-two scale
                 2**(floor(log2(amax)) - 2), elements on the E2M1 grid, clamp to 6
"""

import torch

FP8_MAX = 448.0
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _fp8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    q = (x / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.to(torch.float32) * scale


def block_fp8(w: torch.Tensor, block: int = 128) -> torch.Tensor:
    n, k = w.shape[-2:]
    pn, pk = -n % block, -k % block
    x = torch.nn.functional.pad(w.float(), (0, pk, 0, pn))
    lead = x.shape[:-2]
    x = x.reshape(*lead, (n + pn) // block, block, (k + pk) // block, block)
    scale = (x.abs().amax(dim=(-3, -1), keepdim=True) / FP8_MAX).clamp_min(1e-12)
    x = _fp8(x, scale).reshape(*lead, n + pn, k + pk)
    return x[..., :n, :k].to(w.dtype)


def channel_fp8(w: torch.Tensor) -> torch.Tensor:
    x = w.float()
    scale = (x.abs().amax(dim=-1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
    return _fp8(x, scale).to(w.dtype)


def int4_group(w: torch.Tensor, g: int = 32) -> torch.Tensor:
    *lead, k = w.shape
    if k % g:
        raise ValueError(f"last dim {k} not divisible by group {g}")
    x = w.float().reshape(*lead, k // g, g)
    lo, hi = x.amin(dim=-1, keepdim=True), x.amax(dim=-1, keepdim=True)
    scale = ((hi - lo) / 15.0).clamp_min(1e-12)
    q = ((x - lo) / scale).round().clamp(0, 15)
    return (q * scale + lo).reshape(*lead, k).to(w.dtype)


def mxfp4(w: torch.Tensor, g: int = 32) -> torch.Tensor:
    *lead, k = w.shape
    if k % g:
        raise ValueError(f"last dim {k} not divisible by group {g}")
    x = w.float().reshape(*lead, k // g, g)
    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    scale = torch.exp2(torch.floor(torch.log2(amax)) - 2.0)
    y = (x / scale).abs().clamp(max=6.0)
    grid = torch.tensor(E2M1, device=w.device)
    idx = (y.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    out = grid[idx] * torch.sign(x) * scale
    return out.reshape(*lead, k).to(w.dtype)


def rel_noise(w: torch.Tensor, rel: float = 2.0**-9, seed: int = 0) -> torch.Tensor:
    """Control: multiply each weight by (1 + rel * N(0,1)), about a BF16 half-ulp of noise."""
    gen = torch.Generator(device=w.device).manual_seed(seed)
    return (w.float() * (1 + rel * torch.randn(w.shape, generator=gen, device=w.device))).to(w.dtype)
