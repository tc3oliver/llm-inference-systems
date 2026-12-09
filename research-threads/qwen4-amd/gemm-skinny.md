# Skinny-M GEMM microbench: can an FP8 trunk beat BF16 on gfx942?

**Answer, 2026-12-07: not with any FP8 path vLLM picks today. Two paths could win, and both need the activation
quantization fused into the op that produces the activation.** Raw rows are in
[`data/raw/gemm-bench/`](data/raw/gemm-bench/), described in [`data/README.md`](data/README.md#rawgemm-bench). The
script is `scripts/gemm-bench/skinny_gemm.py`. This feeds the [FP8-trunk decision](DECISION-fp8-trunk.md) and its
"what would reopen it" item 1. Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).

## Result

Trunk GEMM time per decode step is the sum over the 7 fused trunk shapes of calls per token × µs per call. That is
170 GEMMs per token, 2.84 GB of weights in BF16 and 1.42 GB in FP8. One MI300X, image `qwen4-gfx942`.

| scheme (what vLLM uses it for) | M=1 | M=2 | M=4 | M=8 | M=32 |
|---|---|---|---|---|---|
| BF16, vLLM ROCm dispatch (wvSplitK for M ≤ 5, then hipBLASLt) | **1055** | **1138** | **1308** | **1665** | **1757** |
| block FP8, Triton, quant included (trunk A, AITER off) | 3043 | 3178 | 3242 | 3334 | 3631 |
| block FP8, AITER CK, quant included (trunk A, AITER on) | 2341 | 2358 | 2384 | 2394 | 2238 |
| PTPC FP8, `torch._scaled_mm` rowwise, quant included | 1692 | 1689 | 1722 | 1736 | 1827 |
| PTPC FP8, AITER `gemm_a8w8_CK`, quant included | 1721 | 1764 | 1789 | 1814 | 1834 |
| PTPC FP8, `torch._scaled_mm`, GEMM only (quant fused away) | 1156 | 1150 | 1169 | **1174** | **1232** |
| per-tensor static FP8, vLLM `wvSplitKQ`, quant included † | 1061 | 1134 | 1361 | n/a | n/a |
| per-tensor static FP8, `wvSplitKQ`, GEMM only † | **711** | **798** | **989** | n/a | n/a |

† From the second run (`skinny-wvsplitkq.jsonl`, another GPU). Its own BF16 row is 1080 / 1164 / 1312 at M=1 / 2
/ 4. `wvSplitKQ` applies only for M ≤ 4.

- **Measured.** Every FP8 path that includes its activation-quant kernel is slower than BF16 at every M from 1 to
  32, or ties it at best (per-tensor `wvSplitKQ` at M ≤ 2). The block-FP8 paths that trunk A got are 2.2–2.9× BF16
  at M=1. That matches the direction of the serving result in `fp8-trunk.md`.
- **Measured.** The quant kernel alone costs 2.7–3.1 µs per call at every shape and M (`quant_group`,
  `quant_token`). That is the per-kernel floor inside a HIP graph, and as much as a whole BF16 GEMM on 4 of the 7
  shapes (indexer, shared-expert gate_up and down: 2.5–3.0 µs at M ≤ 4).
- **Measured, GEMM only.** With the quant step taken out:
  - per-tensor `wvSplitKQ` is 34% under BF16 at M=1 (711 vs 1080 µs), 31% at M=2 and 25% at M=4;
  - PTPC through hipBLASLt is 29% under BF16 at M=8 (1174 vs 1665) and 30% at M=32.
  BF16 jumps at M=6, where vLLM's skinny kernel stops (n ≤ 5) and hipBLASLt takes over. That jump is where PTPC
  wins.
- **Observed in source.** Weight-only FP8 with BF16 activations would avoid the quant step entirely, but the image
  has no such kernel for gfx942. `aiter.gemm_a16w8_asm` is gfx950-only and covers 2 shapes.

## Roofline: what a kernel would have to do

- **Derived.** BF16 at M=1 moves 2.84 GB in 1055 µs: 2.69 TB/s across the trunk, 3.69 TB/s on the largest shape
  (12288×2048) and 2.5–2.8 TB/s on the 2048-row and 9216-row shapes. MI300X peak HBM is 5.3 TB/s.
- **Derived (model).** Assume an FP8 kernel with BF16's best per-shape bandwidth (3.69 TB/s), the measured 2.5 µs
  per-call floor, and no extra kernels. Its trunk time is
  30×6.8 + 10×5.1 + 130×2.5 = 581 µs, against 1055 µs for BF16, a saving of at most 474 µs per step. About 325 µs
  of the 581 µs is the floor of the 130 small calls. Their FP8 bytes (0.47 GB) would take 129 µs at that
  bandwidth. More
  bandwidth cannot shrink them; only fewer kernels can, for example by fusing gate_up with down or the indexer with
  qkv.
- **Derived, the ceiling in TPOT.** Against the official model's c=1 TPOT with AITER on (4.58 ms), 474 µs is 10.3%.
  `wvSplitKQ` with fused quant (369 µs saved) is 8.1%.
- **Inferred: the bench-to-serving discount.** The microbench overstates the serving gap. For block AITER it
  predicts +1286 µs per step and serving measured +501 µs (0.39×). For block Triton the figures are +1988 µs
  against +1173 µs (0.59×). A plausible reason, not isolated: serving already fuses part of the activation
  quantization into RMSNorm (vLLM logged `norm_quant, act_quant` fusions). If the same discount applies to a gain,
  `wvSplitKQ` with fused quant gives about 3–5% TPOT at c=1, under the 5% release gate.
- **What a winning kernel needs (Derived, from the two lines above).** A ≥ 5% TPOT gain at c=1 needs a saving of
  229 µs per step at bench face value. That means a trunk at ≤ 826 µs: `wvSplitKQ` with fused quant already meets
  it. Under the 0.39–0.59 discount, the saving needed is 390–590 µs, so the trunk must be at ≤ 470–665 µs, which is
  at or past the 581 µs ideal. Concretely, that takes all four of:
  - quant fused into the producer, or no activation quant at all (weight-only);
  - ≥ 3.7 TB/s on the 12288- and 9216-row shapes;
  - the 2.5 µs floor on everything else;
  - fewer small kernels.

## Loading a mixed checkpoint (Observed in source, not run)

The two winning paths need a trunk scheme that differs from the experts' 128×128 blocks: per-tensor static, or
per-channel weights with per-token activations.

- `Fp8Config` has one global `weight_block_size`, so one checkpoint cannot mix block experts with a per-channel or
  per-tensor trunk.
- `compressed-tensors` assigns schemes per target, for both `LinearBase` and `RoutedExperts`. But the Qwen4 PLE
  embedding has an FP8 path only under `Fp8Config` and ModelOpt. Under `compressed-tensors` a PLE without a scheme
  loads BF16 (20.48B parameters, 41 GB instead of 20.5 GB). Whether `compressed-tensors` block-FP8 experts run on
  ROCm for this model is untested.
- ModelOpt mixed precision gives the PLE FP8, but its FP8 is per-tensor, so the experts would have to be
  requantized away from the official blocks.

So none of the three loads "official block experts + FP8 PLE + per-channel or per-tensor trunk" without a runtime
change.

## Method

- **Shapes.** Shapes are vLLM's fused modules:
  - `in_proj_qkvz` 12288×2048 (×30 per token), GDN `out_proj` 2048×4096 (×30);
  - `qkv_proj` 9216×2048 (×10), `o_proj` 2048×4096 (×10), `index_qk_proj` 640×2048 (×10);
  - shared-expert `gate_up` 1024×2048 (×40) and `down` 2048×512 (×40).
  The ×40 includes the 10 QSA layers' shared experts.
- **Timing.**
  - One HIP graph per (shape, M, scheme) calls the op once on each of R weight copies spanning ≥ 2 GiB. The
    256 MiB MALL therefore cannot hold them, as in decode, where about 4 GB of other weights stream between two
    calls of one layer.
  - The graph is replayed 20 times and time per call = total / (R × 20). Graph replay excludes launch overhead, as
    vLLM decode does.
- **Inputs and kernels.**
  - Weights are random (std 0.02). Each FP8 output is checked against an FP32 reference for layout: relative error
    0.037–0.040 for every FP8 scheme and 0.0017 for BF16.
  - The per-tensor static activation scale is computed from the same input (a best case; serving would need
    calibration).
  - Block and PTPC quant use the kernels vLLM calls: `per_token_group_quant_fp8`, AITER `per_1x128` and
    `per_Token`, and vLLM `scaled_fp8_quant`.
- **Isolation.** Each run had its own `gpu-lease` and only that GPU's device nodes; `device_count` 1 and the bus id
  are in each file's meta row.
- **Not established.**
  - Whether vLLM's norm and activation fusions would fire for Qwen4's GDN gated norm and hyper-connection outputs.
  - The quality of a per-tensor static or PTPC trunk. Block FP8, the finer-grained scheme, already failed the KL
    gate.
  - Anything at M > 32 or at prefill shapes.
