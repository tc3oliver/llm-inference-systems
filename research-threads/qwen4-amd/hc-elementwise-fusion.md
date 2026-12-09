# HC and elementwise chain at c=1 decode on gfx942: is a fused kernel worth building?

**Status: analysis from the existing c=1 decode kernel trace, 2026-12-07. No prototype built; the decision below is
why.** Labels follow [`EVIDENCE.md`](../../EVIDENCE.md). Source numbers: rocprofv3 trace of the official FP8
checkpoint, one MI300X, `decode:1` scenario, 8 steps, MTP off, AITER off (`a0`) and on (`a1`), aggregated by the baseline profile script;
the rows used are in [`data/raw/hc-fusion/chain-decode1.csv`](data/raw/hc-fusion/chain-decode1.csv).
Eight steps under a profiler is a small sample; kernel durations here are per-launch averages from it.

## What is in the step

| | AITER off | AITER on |
|---|---|---|
| kernel time per step | 8,224 us | 6,405 us |
| wall span per step | 7,608 us | 7,781 us |
| launches per step | ~1,394 | ~1,160 |
| HC chain (all kernels of the 78 HC sites) | ~1,865 us (22.7%) | ~877 us (13.7%) |
| per HC site | 23.9 us, 5 launches | 11.2 us, 3 launches |

(**Observed** per-kernel rows; the site totals are **Derived**.) The trace shows 78 two-stage HC launches per step; the
model has 40 layers with two HC sites each, so 78 is probably 80 minus two sites that skip the stage (not checked).

- **AITER off, per site:** `_hc_combine_norm` (4.5 us), down+inject GEMM (`wvSplitK`), `_hc_silu` (4.2 us), up GEMM
  (`wvSplitK`), `_hc_gate_mix` (4.1 us). The GEMMs sit in the trace's "dense GEMM" bucket: `wvSplitK` launches drop
  from 444 to 288 (156 = 2 x 78) when AITER turns on, which is how the HC GEMMs are identified (**Derived**).
- **AITER on, per site:** `gr_skinny_down_hc4_h8192_np272` (5.67 us), `gr_skinny_up_hc4_hs2048_r256` (4.14 us) and
  a small Triton pointwise combine (1.84 us, 38 launches). These are the AITER FlyDSL two-stage kernels, enabled on
  CDNA3 for up to 4 tokens (`_aiter_ops.is_hc_two_stage_enabled`, `hyperconnection.py` in `vllm/models/qwen4_exp/amd`).
  The fused `amd_kernels.norm.hc_mix` kernels (up to 192 tokens) are gfx950-only (`is_hc_fused_enabled` requires CDNA4).
- So most of what a fused HC kernel could deliver already exists on gfx942 behind `VLLM_ROCM_USE_AITER` (F18): turning
  it on takes the HC chain from about 1,865 to 877 us per step (**Derived**, not matched in time: two profiled runs).

## Decision on a whole-site fused HC kernel

**Not worth building now (Inferred from the numbers; no kernel was written).**

- Bound from bytes: a site reads w_down 272 x 8192 and w_up 8192 x 256 in BF16, 8.65 MB. At a peak of about
  5.3 TB/s that is 1.6 us; the two AITER kernels run at about 0.8 and 1.0 TB/s (5.67 and 4.14 us). So the kernels are
  launch- and latency-bound, not bandwidth-bound, and the headroom against the floor is about 6 us per site, about
  0.5 ms per step (**Derived**, optimistic, because the floor ignores that the up GEMM needs the whole 256-wide
  low-rank vector).
- That dependency (a K = 8192 reduction, then silu, then a 256-to-8192 projection) is why the existing design is
  two kernels: one kernel would need a grid-wide synchronization or flag-based cross-workgroup handoff. A prototype of
  that on gfx942 is a FlyDSL or hand-written kernel project with an uncertain gain of a few percent of kernel time
  (**Not established**), and the one safe piece, removing the 1.84 us pointwise combine at 38 sites, is about 70 us
  per step, about 1.1% (**Derived**).
- Upstream is already there: the AITER two-stage kernels are the upstream answer, and ATOM#3994 reportedly showed no
  gain on gfx942 (per the task brief; **not re-read**, so treat as unverified).
- So the HC action items are the flag (F18) and, if anything, the two AITER kernels' own latency (an AITER issue,
  not a vLLM change).

## Elementwise: a better target

With AITER on the trace's elementwise bucket is 1,372 us (21.4%) in 288 launches, but a regex artefact inflates it: the
"fill" pattern also matches `topk_gating_kernel_prefill` (the router top-k) and `silu` matches the routed-expert
`act_and_mul`. By kernel, per step (40 layers each):

| kernel | us / step | what it is |
|---|---|---|
| `fillBufferUnAligned` (memset) | 215 | buffer zeroing, source not traced |
| `topk_gating_kernel_prefill` | 214 | router top-k (MoE, not glue) |
| `sigmoid` (ATen) | 206 | shared-expert gate |
| `triton_poi_fused_mul_silu_slice` | 200 | shared-expert activation |
| `act_and_mul` silu (AITER) | 189 | routed-expert activation (inside the MoE) |
| binary `mul` (ATen) | 163 | shared output times its gate |

- The shared-expert gate is applied as `sigmoid(gate(x)) * shared_out` (`expert_gate` of `Qwen3NextMLP`, from the
  vLLM source in the image, not traced to the call): two tiny kernels per layer, about 9.4 us of kernel time and two
  launches. One fused pointwise kernel, or folding it into the shared down projection's epilogue, removes one to two
  launches per layer: **about 160 to 330 us per step, 2.5% to 5% of kernel time (Derived upper range)**. This is
  small but certain, and it is a vLLM-side change (the runtime fork), not this repository.
- `fillBufferUnAligned` (215 us, 40 launches) is the other glue target. Where the memset comes from was not found in the
  trace and was not traced in source; finding its owner is the first step. If it is avoidable (for example an output
  buffer that the next kernel fully overwrites), it is another 2.5% to 3%.
- The wall span exceeds kernel time by 1,376 us (17.7%) with AITER on: gaps between launches. Removing launches also
  removes gaps, so the step-time gain can be larger than the kernel-time gain. Whether it is was not measured
  (**Not established**).

## What would settle it

1. Trace the memset and the sigmoid/mul pair to their call sites (a `torch.profiler` run with stacks on one decode step).
2. If the shared-expert gate pair fuses cleanly, prototype it in the runtime fork and A/B c=1 decode TPOT with
   matched-in-time rounds (the effect, 2.5% to 5%, is near the 1% noise seen between repeats in F20, so it needs the
   ABAB x 3 protocol).
3. Only then reconsider HC, and as an AITER latency question.
