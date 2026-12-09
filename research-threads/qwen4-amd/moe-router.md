# MoE router, sort and input quant at decode on gfx942

Question: the MoE glue between the router GEMM and the expert GEMMs (router top-k, token sort, activation quants) is
726 us and 120 launches per c=1 decode step with AITER on (`kernel-profile.md`, `moe_other`, eager profile). How much
of it can an existing AITER path or a fusion recover? Labels follow [`EVIDENCE.md`](../../EVIDENCE.md). Data:
[`data/raw/moe-router/`](data/raw/moe-router/).

## Result

**On the image build (aiter 0.1.29.post1), AITER's FlyDSL sort routed to decode sizes only gives -2.2% c=1 TPOT (Measured, 3/3 pairs, no overlap).** It is an
existing kernel that AITER ships behind an opt-in env flag; the change is a 42-line dispatch rule in `aiter/fused_moe.py`
([`aiter-fused_moe-oneshot-sort.diff`](scripts/moe-router/aiter-fused_moe-oneshot-sort.diff)). c=8 moves -1.0% within
the round spread; c=32 does not move, as expected, because the rule leaves M = 32 on the default sort.

On AITER main the default sort is already faster. The same idea, capped at 8 tokens, saves about 1 us per layer
there, roughly 1% of c=1 TPOT (**Derived** from a microbench on a main build). See "On AITER main" below.

## Kernel sequence (Observed, `kernels-a1-mtp0.csv`, decode:1)

Per MoE layer with AITER on: router GEMM (counted in `dense_gemm`), `topk_gating`, Opus `moe_sorting`, per_1x128 FP8
quant of the MoE input, split-K workspace memset, CK stage-1 GEMM, `act_and_mul`, per_1x128 quant of the stage-2 input,
CK stage-2 GEMM. There is no separate sum kernel (stage 2 accumulates atomically into the sort's zeroed buffer). The
memset and `act_and_mul` belong to stage-1 split-K and are covered in [`moe-memset.md`](moe-memset.md); they are not
part of this page.

## Ceiling (Measured, graph replay, `ceiling-opus.jsonl`)

Each kernel alone as a CUDA graph of 40 layer instances, us per layer:

| M | floor (1-element add) | gate | sort | q1 | q2 | chain of the four |
|---|---|---|---|---|---|---|
| 1 | 1.77 | 3.97 | 7.04 | 1.96 | 2.03 | 14.89 |
| 8 | 1.79 | 3.96 | 7.81 | 2.05 | 2.09 | 15.91 |
| 32 | 1.78 | 3.95 | 5.41 | 2.06 | 2.11 | 13.54 |

- At M = 1 the chain is 596 us per step over 40 layers, about 13% of a 4.58 ms TPOT (**Derived**).
- A fusion of gate + sort + q1 that costs no more than its largest part would save up to 5.9 us per layer
  (**Derived**). That is above the 3% stop rule, so the work continued.
- The sort is the outlier: 7 us for eight (token, expert) pairs at M = 1.

## Existing paths (source read, 2026-12-07; image and AITER main `5353593cdee9`)

- **Quant fused into the sort** exists only for MXFP4 and MXFP8 (`fused_dynamic_mxfp{4,8}_quant_moe_sort`,
  `_fused_decode_sort_quant`, the latter for hidden 4096 and FlyDSL stage 1). There is none for FP8 per_1x128, whose
  scales the CK block-scale stage 1 reads per token, unsorted.
- **Router top-k** (Measured, `gate.jsonl`): `topk_gating`, which vLLM already uses on gfx942, is the fastest. M = 1:
  3.98 us, against AITER `topk_softmax` 6.25 and vLLM `topk_softmax` 8.42, with the same expert sets. No gain there.
- **Sort backends** (Measured, `ceiling-sort-*.jsonl`): Opus (default), CK (`AITER_USE_CK_MOE_SORTING=1`) and FlyDSL
  (`AITER_USE_FLYDSL_MOE_SORTING=1`):

| M | Opus | CK | FlyDSL |
|---|---|---|---|
| 1 | 7.04 | 6.53 | **4.06** |
| 8 | 7.81 | 7.17 | **4.31** |
| 32 | 5.41 | 5.52 | 5.47 |

## Why not the env flag

- For this shape, the FlyDSL sort runs its one-workgroup (one-shot) kernel up to M = 16. Above that it uses multiphase
  kernels with a shared cached workspace. That covers c=32 decode, MTP verify steps of more than 16 rows, and every
  prefill (**Observed**, `moe_sorting_get_workspace_size`).
- The multiphase path in this image lacks the merged LDS-race fix ROCm/aiter#7349 (wrong sorts under contention
  measured on MI355X there).
- It also has an open shared-workspace issue, ROCm/aiter#7354 (concurrently replayed graphs). The fix, #7355, is open
  at the time of writing.
- Multiphase is not faster at M = 32 anyway.
- The overlay therefore sends a sort to FlyDSL only on gfx942, without an EP mask or device token count, when no backend
  is forced, and when FlyDSL would run one-shot. Every other sort keeps the Opus path. `ceiling-overlay.jsonl` confirms
  the dispatch: M = 1 4.03 us, M = 8 4.31, M = 32 5.42.

## Correctness (Measured, `sort-check.jsonl`)

M = 1-8, 12, 16, 24, 32, random routing:
- The two sorts give identical valid counts and identical per-expert (token slot, weight) sets.
- Both zero the output buffer.
- `fused_moe` output differs from the default by at most 7.6e-6, the same as the default sort run twice (atomic order).

End-to-end quality was not measured. The sort changes no arithmetic, only the order of entries inside an expert block.
The results are therefore expected to stay inside the atomic-order nondeterminism already present (**Inferred**).

## End to end (Measured, `e2e.csv`)

Official FP8, AITER on, the image's vLLM. Stock against the same image with the overlay mounted. One server at a time on
one GPU, fresh server per round, A B A B A B, random 1,024 in / 256 out. Every server log holds exactly the requests of
its own cells (284 per server; the script checks each cell).

| c | stock TPOT ms (3 rounds) | overlay TPOT ms (3 rounds) | median change | output tok/s |
|---|---|---|---|---|
| 1 | 4.574 / 4.578 / 4.600 | 4.460 / 4.495 / 4.479 | **-2.2%** (3/3) | 203.9 -> 208.6 |
| 8 | 8.173 / 8.153 / 8.177 | 8.012 / 8.089 / 8.185 | -1.0% (2/3; ranges overlap) | 874.5 -> 880.7 |
| 32 | 12.876 / 12.799 / 12.837 | 12.957 / 12.820 / 12.764 | -0.1% (1/3) | 2128.5 -> 2128.9 |

- The c=1 gain, about 100 us per step, fits the microbench delta of 3.0 us x 40 layers = 120 us (**Derived**).
- A first run of these arms was discarded: it shared a fixed port and container name with another job, and its servers
  logged about 120 requests more than their own.

## Fusing gate + sort + q1 further (feasibility, not built)

- **Feasible without a cross-block handoff** (source read). In the FlyDSL one-shot kernel, block 0 does the whole sort in
  LDS. The other blocks only zero the output buffer and do not depend on block 0. Gate (router logits only) can run in
  block 0 before the sort; q1 (hidden states only) can run in the zeroing blocks.
- **Realistic bound.** Gate and sort would run one after the other in block 0. A fused kernel would cost about one launch
  floor plus both work parts: 1.77 + (3.98 - 1.77) + (4.03 - 1.77), about 6.2 us, against 9.97 us for the three after
  the sort change. That saves about 3.7 us per layer, roughly 150 us per step, about 3% at c=1 (**Derived** from
  isolated kernel times; it assumes the work parts add and that the floor is the per-kernel boundary cost).
- Not prototyped: the bound sits at the stop rule. It also needs a new FlyDSL kernel, which this task said to try only
  after existing paths.

## On AITER main (Measured, task #41)

The PR form is commit `510c4bba` on top of AITER main `f3f7f029ae64`, a change to `aiter/moev2/segments/sort.py`. It
was JIT-built from source in the same image, with no module from the image's AITER loaded.
- **What changed on main since the image.** The default Opus sort is faster: 5.1-5.4 us against 7.0-7.8 us at M = 1-8.
  `topk_gating` is faster too (3.15 against 3.97 us). The multiphase FlyDSL sort has the #7349 barrier. The one-shot
  limit (M <= 16 here) and the Opus default are unchanged. The shared multiphase workspace (#7354) is still there.
- **The one-shot limit is the wrong cutoff on main.** With the rule as in the image overlay, FlyDSL is 0.4-0.65 us
  slower than Opus at M = 9-16 ([`main-ceiling-oneshot-only.jsonl`](data/raw/moe-router/main-ceiling-oneshot-only.jsonl)).
  The one-shot kernel walks tokens in chunks of 8 rows (`sub_unroll = 8`), and M = 9 starts a second chunk (source).
  The PR caps the rule at M <= 8.
- **Final rule, stock against patched** ([`main-ceiling.jsonl`](data/raw/moe-router/main-ceiling.jsonl), two rounds
  each, alternated):
  - M = 1-8: sort -0.92 to -1.16 us per layer, chain -0.77 to -1.10 us.
  - M = 9, 12, 16, 17 and 32: within +/-0.1 us.
  - That is about 40-45 us per c=1 step over 40 layers, roughly 1% of TPOT (**Derived**; not measured end to end on
    main).
- **Equivalence** ([`main-sort-check.jsonl`](data/raw/moe-router/main-sort-check.jsonl)). The rule takes FlyDSL at
  M = 1-8 and not at 12-32. All 13 M values have identical per-expert sets, moe_buf is zeroed, and the `fused_moe`
  difference against Opus is <= 7.6e-6, the same as Opus against itself.
- **Quality** ([`main-kl.jsonl`](data/raw/moe-router/main-kl.jsonl), KL_64 at `max_num_seqs` 1, so every MoE call has
  M = 1 and takes the new path):
  - stock 0.01771 and 0.01727 (top-1 0.9075, 0.9049);
  - patched 0.01738 and 0.01736 (top-1 0.9092, 0.9053).
  - The patched runs fall inside the stock runs' own spread.
- **Correction to the image result above.** The -2.2% c=1 e2e was measured with the image's slower Opus sort. On main
  the same change is worth about half of that per sort (Derived from the microbench). The image figure stays as measured
  for that build and does not transfer to main.

## Upstream

- AITER main still has the FlyDSL sort as opt-in only (`aiter/moev2/segments/sort.py`). No open PR routes decode-size
  sorts to it on gfx942 (searched "FLYDSL_MOE_SORTING", "flydsl moe sorting", "moe_sorting default", "sorting gfx942").
- Prepared as an AITER PR (commit `510c4bba`, branch `perf/gfx942-decode-flydsl-oneshot-sort`). It is not opened at
  the time of writing. The draft body is kept outside the repository until the PR exists.

## Not established

- MTP k >= 1: verify steps of up to 16 rows take the new path and larger ones do not. Not measured.
- gfx950: the rule is gated to gfx942 because nothing was measured on gfx950.
- Quality beyond the kernel-level equivalence above.
