# MoE glue at c=1 decode: the shared-expert fusion flag works once the shared expert is FP8

**Status: one flag, measured; no kernel written. 2026-12-07.** Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).
Follows [`hc-elementwise-fusion.md`](hc-elementwise-fusion.md), which found the shared-expert gate and its glue
to be the cheap target. Data: [`data/raw/moe-glue/`](data/raw/moe-glue/).

## Result

- **Who owns the glue (source read, not a stack trace):** the `sigmoid` and the binary `mul` come from
  `Qwen3MoeMLP.forward` in the image's vLLM (`model_executor/models/qwen3_moe.py`, the `expert_gate` branch):
  `out = F.sigmoid(self.expert_gate(x)[0]) * out`, run once per layer after the shared expert's down projection.
  The `triton_poi_fused_mul_silu_slice` kernel is the shared expert's activation (`maybe_fused_act_quant`). A
  `torch.profiler` run with stacks did not attach python frames to the GPU kernels, so the owner of the
  `fillBufferUnAligned` memset (215 us per step) is **not found** (**Not established**).
- **The existing upstream switch removes all of it:** `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1` folds the
  shared expert into the AITER routed MoE as one more expert and applies the gate's sigmoid inside the top-k
  kernel (`AiterSharedRoutedFusedMoERouter`). It is off by default.
- **On the official checkpoint it refuses (Observed):** the server logs "cannot be enabled - skipping shared-expert
  fusion: FP8 ignores routed and shared experts inconsistently at `<shared_expert>`" and "AITER fused shared
  experts: disabled on all 40 MoE layer(s)". The official FP8 checkpoint keeps the shared expert in BF16 while the
  routed experts are FP8, and the fusion needs both the same.
- **On a checkpoint with an FP8 shared expert it engages (Observed):** hf-scout's trunkA (GDN, QSA, indexer and
  shared expert in block-FP8) logs "enabled on MoE layer(s) [0 .. 39]".
- **Speed, matched in time (Measured):** trunkA with AITER on, flag off (arm A) against flag on (arm B), two servers
  on one leased GPU, benches alternated A B B A A B, three per arm and concurrency, 1,024-token prompts, 256 output
  tokens, bus id of the GPU checked:

  | | flag off | flag on | change |
  |---|---|---|---|
  | c=1 median TPOT (3 runs) | 5.110 ms (5.110 / 5.110 / 5.112) | 4.921 ms (4.921 / 4.921 / 4.922) | -3.7% |
  | c=8 median TPOT | 8.285 ms (8.259 to 8.347) | 8.010 ms (8.005 to 8.074) | -3.3% |
  | c=1 output tok/s | 183.0 | 191.7 | +4.8% |
  | c=8 output tok/s | 843.0 | 875.0 | +3.8% |

  Repeats within an arm differ by under 0.4%, so the gap is several times the spread. TPOT is higher than in other runs
  (5.1 ms against about 4.6 ms) because two servers share the GPU at 0.45 memory each; only the ratio is the claim.
- **The gain is the size predicted:** the glue analysis put the shared-expert gate pair at 2.5% to 5% of kernel
  time, and the measured step-time change is 3.3% to 3.7% (**Derived** comparison; the flag also removes the shared
  expert's own GEMMs and activation, which the analysis did not count separately).
- **Quality (Measured, KL against the official FP8 reference, `max_num_seqs` 1, same corpus):** official with AITER
  on 0.0172; official with the flag requested but refused 0.0179 (the same engine path); trunkA with AITER on and the
  flag 0.0230, against 0.0242 for trunkA without it in the default stack. All within the 0.015 to 0.017 that unchanged
  weights show under a changed kernel path ([`quality-instrument.md`](quality-instrument.md)), so the flag is not
  distinguishable from a re-rounding on this instrument. The fake-quant sweep puts shared-expert FP8 at the control
  level (0.0173 against 0.014 to 0.016).

## What it means

The gain needs a checkpoint whose shared expert is FP8. That is a small variant of the trunkA build (shared-expert
tensors only, 40 layers x 3 projections of 512 x 2048), not the whole trunk, and the sweep shows no resolvable
quality cost for that component. A shared-expert-only FP8 checkpoint would isolate the flag's effect from GDN and QSA
FP8 (this run kept trunkA's other FP8 tensors in both arms, so they cancel). **Not established:** task scores of a
shared-expert-only variant, other concurrencies, long context, MTP, and whether the memset disappears (the kernel
trace was not repeated with the flag on).

## What was not done

- No kernel prototype: the upstream flag is the minimal fusion, so the worktree step was unnecessary.
- No GSM8K or tool-call run with the flag; that belongs with building the shared-expert-only checkpoint.
- Not traced: `fillBufferUnAligned`. Repeat `hc-elementwise-fusion.md`'s kernel aggregation with the flag on.
