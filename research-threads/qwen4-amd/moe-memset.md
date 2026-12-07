# The per-layer memset in decode MoE (fillBufferUnAligned)

Question: what launches the 40 `fillBufferUnAligned` kernels per decode step inside `mlp.experts` (~2 us each in a
c=1 eager trace), can it be folded away, and what would that buy?

## Owner (Observed, then controlled)

- Observed: with per-module `record_function` ranges, every launch lands inside `mlp.experts`. Wrapping the AITER
  sort and stage functions shows it is outside `moe_sorting_opus_fwd` and sits between the input-quant kernel and the CK
  stage-1 GEMM in the kernel stream ([`kernel-seq.csv`](data/raw/moe-memset/kernel-seq.csv),
  [`owner-by-module.txt`](data/raw/moe-memset/owner-by-module.txt)).
- A Python-level `Tensor.zero_` trace over a decode step shows no MoE call, so it is not `moe_buf.zero_()` (my earlier
  guess in `shared-expert-fp8.md`, now corrected there).
- Cause (source): at M=1, top-k 8, 256 experts, inter 512, model 2048 on 304 CUs, `get_ksplit` in
  `aiter/fused_moe.py` returns 8, so stage 1 runs split-K. `ck_moe_stage1` allocates an fp32 `[rows, 1024]` workspace; the
  CK block-scale device op zeroes it with a hipMemsetAsync (its comment: "CK kernel zeros this buffer via
  hipMemsetAsync when KBatch > 1"), the split GEMM accumulates atomically, and `silu_and_mul` then reads the fp32
  workspace.
- **Control (Measured):** `AITER_KSPLIT=1` disables the split. Fill kernels in the trace: 200 -> 0, and the separate
  `act_and_mul` kernel also disappears (the GEMM applies the activation).

## What it is worth

Per layer at c=1, from the same two traces (eager, so durations are a guide, not graph numbers):

| path | kernels between the input quant and the second quant | us |
|---|---|---|
| default (split-K 8) | GEMM 8.1 + memset 2.0 + act_and_mul 2.5 | 12.6 |
| `AITER_KSPLIT=1` | GEMM 13.1 | 13.1 |

The non-split GEMM costs what the split GEMM, memset and activation cost together. Removing the memset and the
activation kernel by dropping split-K therefore gains nothing at c=1 on this shape.

End to end, one server per GPU, official checkpoint, AITER on, ABAB x3, median TPOT of three rounds
([`speed.csv`](data/raw/moe-memset/speed.csv)):

| concurrency | default | `AITER_KSPLIT=1` | change |
|---|---|---|---|
| 1 | 4.588 | 4.596 | +0.2% (within noise) |
| 8 | 8.193 | 8.011 | -2.2% |
| 32 | 12.757 | 12.654 | -0.8% (ranges overlap) |

So the 215 us/step figure is not a recoverable 4% of TPOT: it is the launch cost of a memset that the alternative path
replaces with a slower GEMM. The ceiling for a fold that keeps split-K and removes only the memset launch is about
2 us x 40 = 80 us/step (about 1.7% of 4.6 ms), **Derived** from the eager trace, and it would be smaller if graph replay
hides part of it. Not established: the graph-mode memset duration.

## Fold options and what was done

- Upstream state: ROCm/aiter PR 3457 ("Fused SplitK zero-init for FP8 a8w8 blockscale GEMMs") did the same fold for
  the dense GEMM (the preceding quant kernel zeroes Y) and is closed; PR 3615 skipped a dead zero-fill in the FlyDSL
  split-K MoE stage 1. No open PR found for the CK MoE stage-1 workspace. (Search by title only, 2026-12-07.)
- A real fold means changing the CK block-scale device op or the input-quant kernel in AITER C++ and rebuilding the
  kernel instance. **Not prototyped:** the control bounds the gain at about 1.7% at c=1 and nothing was measured above
  that, so a C++ rebuild was not started. The Python layer cannot skip the memset (it is inside the CK op).
- Not a PR candidate on this evidence.

## Side finding

`AITER_KSPLIT=1` gave -2.2% at c=8 (rounds 8.007-8.017 vs 8.125-8.241, no overlap). The default heuristic's split-K
choice may be wrong for M around 8 on this shape; this is a config-level lead, not a measured fix, and c=1 and c=32
do not show it. A tuned-row or heuristic check at M=4..32 would settle it.

## Is AITER's split-K heuristic wrong for gfx942? (task #31)

**Short answer: yes, for this shape.** `get_ksplit` (`aiter/fused_moe.py`) splits stage 1 whenever `token * topk <= experts` and
the tile grid is below the CU count. For E256, top-8, inter 512, model 2048 on 304 CUs it returns 8, 4, 2, 2, 2 for
M = 1, 2, 4, 6, 8 and 0 from M = 12. Split-K here pays a workspace memset, atomics and a separate `act_and_mul` (see above), so
it only wins where the GEMM is badly starved of CUs.

**Microbench (Measured).** `aiter.fused_moe.fused_moe` on random FP8 block-scale weights of the model's shape (E256, top-8, 1024x2048 and
2048x512 per expert), 8 distinct routings per graph, caches flushed, one process per setting, median us per call
([`ksplit-microbench.csv`](data/raw/moe-memset/ksplit-microbench.csv)):

| M | heuristic ksplit | default us | `AITER_KSPLIT=1` us | change |
|---|---|---|---|---|
| 1 | 8 | 31.6 | 32.9 | +4.2% (split wins) |
| 2 | 4 | 38.7 | 36.6 | -5.4% |
| 4 | 2 | 49.4 | 47.3 | -4.2% |
| 6 | 2 | 62.5 | 58.7 | -6.1% |
| 8 | 2 | 74.3 | 68.3 | -8.1% |
| 12 to 32 | 0 | 90 to 143 | same | within 0.4% (control: identical path) |

Forcing split 2, 4 or 8 at M >= 12 is slower than no split by 2% to 16% (worst at M = 32; `ksplit-microbench.csv`). Outputs differ between
settings by 1% to 2.5% of the max value, but the same setting run twice at M >= 12 differs by 0.7% to 0.8% (atomic
accumulation, as in F-notes on AITER non-determinism), so these differences are not a quality signal; they were not graded
for quality here.

**End to end (Measured, official FP8, AITER on, one server per GPU, ABAB x3, median of 3 rounds,
[`ksplit-e2e.csv`](data/raw/moe-memset/ksplit-e2e.csv)):**

| concurrency (M, no MTP) | default TPOT ms | `AITER_KSPLIT=1` | change |
|---|---|---|---|
| 2 | 5.336 | 5.266 | -1.3% |
| 4 | 6.332 | 6.211 | -1.9% |
| 8 | 8.198 | 7.988 | -2.6% |
| 16 (control, heuristic already 0) | 9.580 | 9.547 | -0.3% |

The c=16 control shows no effect where the heuristic already picks no split, as it should. c=1 (M = 1) is flat (+0.2%, earlier run),
where the microbench says split-K wins by 4%.

**MTP k=1 (not established).** The MTP server was unstable in this run: of 18 planned benchmark runs 7 produced no results
(the server was unreachable at c=4 in 5 of 6 attempts, in both arms, and in the first round of the second arm), so the flag is not the cause.
At c=1 (M = 2 per step) the usable pairs give 4.20 ms (default, 2 rounds) vs 4.10 ms (`AITER_KSPLIT=1`, 2 rounds), -2.4%; at c=2 the default
arm ranges from 5.18 to 6.03 ms, too noisy to compare. n = 2 per arm is not enough. Failed rows are in the CSV with empty TPOT.
The MTP c=4 crash itself is not investigated.

**Candidate AITER change (not opened).** Restrict the split to the case where it wins: for this shape that is `token * topk <= 8`
(M = 1 only). A general form is to require `tg_num * 8 <= cu_num` instead of `tg_num < cu_num`
(M = 1: 32 <= 38 splits; M = 2: 64 > 38 does not). That constant is fitted to one shape on one GPU: **it is not established for
other models or other CU counts**, and a PR would need the same scan on at least one other E/top-k/inter shape, or a tuned-CSV row with
`ksplit` 0 for M = 2 to 8 instead. Gain on this model if applied: -1.3% to -2.6% TPOT at c = 2 to 8 without MTP.
