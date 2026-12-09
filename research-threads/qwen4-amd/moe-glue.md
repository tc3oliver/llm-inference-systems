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

## Official checkpoint, default path, 2026-12-08

Question: with no checkpoint change, can the shared-expert glue (activation, gate sigmoid, output times gate; 569 us and 120 launches in the c=1
trace, [`aiter-other.md`](aiter-other.md)) be removed? Data: [`data/raw/moe-glue/shared-gate-ceiling.jsonl`](data/raw/moe-glue/shared-gate-ceiling.jsonl),
script [`scripts/moe-glue/shared_gate_ceiling.py`](scripts/moe-glue/shared_gate_ceiling.py). Kernel-level microbench only, no end-to-end run yet.

### What runs today (Observed, source read of the image's vLLM, nightly `899943466f2d`)

- `Qwen4ExpSparseMoeBlock` inherits `Qwen3NextSparseMoeBlock`; on AMD the shared expert runs inside `FusedMoE`, as `Qwen3MoeMLP.forward`:
  gate_up GEMM, `maybe_fused_act_quant` (a compiled silu x mul), down GEMM, then `F.sigmoid(self.expert_gate(x)[0]) * out`. That tail is three
  launches plus the gate GEMV itself (`[M, 2048] x [2048, 1]`, dispatched to `rocm_unquantized_gemm`). It sits behind a custom op, so the compiler
  does not fuse it.
- The AITER fusion flag cannot take this shared expert (`moe-glue.md` above). The refusal is in `is_shared_expert_quant_fse_compatible`: for an `Fp8Config`
  it requires routed and shared experts to be ignored the same way, and the official checkpoint ignores only the shared expert.

### Options

| option | what it removes | status |
|---|---|---|
| (a) one row-fused kernel for gate dot, sigmoid and multiply | the gate GEMV, sigmoid and mul launches | exists: vllm#43190, open since 2026-05-20, review required, edits `qwen3_moe.py`; Triton, runs on ROCm |
| (a2) fold the gate into the activation kernel: scale `silu(a) * b` by `sigmoid(x . wg)` before the down GEMM | the same three launches, and the activation launch is reused | not upstream; my kernel in the script; the down GEMM is linear, so the result is equal in real arithmetic |
| (b) let the AITER fusion take a BF16 shared expert | all of the glue plus the shared expert's two GEMMs | not upstream; `ONLINE_SHARED_EXPERT_QUANTIZERS` has only MXFP4, so a block-FP8 entry and a relaxed check are needed |
| (c) anything already merged | nothing found | searched vllm and aiter PRs for the shared-expert gate and fusion; ROCm/aiter#5652 (merged) folds the gate GEMV into `topk_softmax`, which does not apply to Qwen4's router |

### Bound (Measured, graph replay, 40 layer instances, us per layer; M = rows per step)

| M | floor | default (act, gate, sigmoid, mul) | vllm#43190 kernel (+ act) | own row-fused (+ act) | fold (1 launch) |
|---|---|---|---|---|---|
| 1 | 1.79 | 8.23 | 3.44 | 3.70 | 1.78 |
| 4 | 1.79 | 9.54 | 3.69 | 3.86 | 1.88 |
| 8 | 1.80 | 13.69 | 3.62 | 3.92 | 1.88 |

Per step over 40 layers, at M = 1: #43190 removes 191 us, the own row-fused kernel 181 us, the fold 258 us. Against the 4.58 ms c=1 TPOT
(**Derived**): **4.2%, 4.0% and 5.6%**. M = 4 is the MTP3 step. The `default` column uses the gate GEMV the model really dispatches
(`torch.ops.vllm.rocm_unquantized_gemm`); with a plain `F.linear` the default is 13.2 us at M = 1, so the bound would be larger, and the
dispatched op is the one to trust.

Error against an fp32 reference (relative L2, 4,096 random rows): default 0.00463, row-fused 0.00431, fold 0.00398 (**Measured**, random weights, not a model quality result).

### Reading

- These are kernel-time bounds in an isolated graph. They are not an end-to-end gain: the c=1 step also has gaps and overlap that this
  does not model, and the earlier trace-based estimate of the same glue was 2.5% to 5% (`hc-elementwise-fusion.md`), of which the flag measured 3.7% (above).
  The 4.0% to 5.6% should be read as a ceiling, not a prediction (**Not established**: the end-to-end effect).
- The fold gains 1.6 points over (a) only because it also drops the activation's own launch and the gate GEMV's read of `x`. It changes the order of
  rounding (the scale is applied before the down GEMM), which the error check above puts at the same size as today's, but it has no upstream owner.
- (b) is not bounded here. On the FP8-shared-expert checkpoint the flag measured -3.7% at c=1, which is less than the glue bound of (a), because (b)
  puts the shared expert into the CK expert loop as one more slot. The two do not add. (b) also needs a load-time BF16 to block-FP8 quantizer and a
  relaxed compatibility check, and it changes the shared expert's numerics, which (a) does not.

### Do / don't

Outcome: (a) was measured end to end in [`shared-expert-gate-e2e.md`](shared-expert-gate-e2e.md) (F58): +0.5% at c=1 on the
default path, below the 3% gate, because the shared expert already runs on an overlapped stream.


- **Do:** take (a) first. Apply vllm#43190 (or its kernel) to the image's `Qwen3MoeMLP` and run the ABAB x 3 c=1 and c=8 TPOT protocol; nothing here needs
  a new kernel. Check that the PR still merges onto current `qwen3_moe.py`, where `maybe_fused_act_quant` now sits in the same function (**Not established**: it was
  not rebased here). If it measures at least 3% at c=1, it is an upstream candidate: a review and a gfx942 result on an existing PR, not a new PR.
- **Don't** write a new gate kernel, and don't start (b) yet: it overlaps (a)'s gain, needs two code changes in the quantization utilities, and changes the shared expert's weights.
- The fold (a2) is worth a look only after (a) is measured, as an extension of the same PR.
