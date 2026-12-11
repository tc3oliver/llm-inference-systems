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

**End to end, global `AITER_KSPLIT=1` (a headroom bound, not the proposed heuristic: it also turns off the split at M = 1, where the microbench says it wins). Measured, official FP8, AITER on, one server per GPU, ABAB x3, median of 3 rounds,
[`ksplit-e2e.csv`](data/raw/moe-memset/ksplit-e2e.csv)):**

| concurrency (M, no MTP) | default TPOT ms | `AITER_KSPLIT=1` | change |
|---|---|---|---|
| 2 | 5.336 | 5.266 | -1.3% |
| 4 | 6.332 | 6.211 | -1.9% |
| 8 | 8.198 | 7.988 | -2.6% |
| 16 (control, heuristic already 0) | 9.580 | 9.547 | -0.3% |

The c=16 control shows no effect where the heuristic already picks no split, as it should. c=1 (M = 1) is flat (+0.2%, earlier run),
where the microbench says split-K wins by 4%.

**MTP k=1 (invalid).** The MTP cells shared the fixed port 8311 and container name of the earlier `ab_seq.sh` with another job's run, so the
"server unreachable" failures were that collision (the other job removed the container), not an MTP crash, and the rows that completed saw foreign requests.
No MTP result from this section is usable. The MTP-off rows above are clean: every server log has exactly 240 completion requests, the count the cells send.

**Candidate AITER change (not opened).** Restrict the split to the case where it wins: for this shape that is `token * topk <= 8`
(M = 1 only). A general form is to require `tg_num * 8 <= cu_num` instead of `tg_num < cu_num`
(M = 1: 32 <= 38 splits; M = 2: 64 > 38 does not). That constant is fitted to one shape on one GPU: **it is not established for
other models or other CU counts**, and a PR would need the same scan on at least one other E/top-k/inter shape, or a tuned-CSV row with
`ksplit` 0 for M = 2 to 8 instead. Gain on this model if applied: -1.3% to -2.6% TPOT at c = 2 to 8 without MTP.

### Follow-up: bucketed M, patched heuristic, second and third shape, and the 2x-inter hypothesis

**The M = 9 oddity is explained (Observed).** `fused_moe` calls `get_2stage_cfgs(get_padded_M(M), ...)`, so `get_ksplit` sees the
next power of two of M, not M (the `AITER_LOG_LEVEL=INFO` lines print token 4, 8, 16 for M = 3, 5 to 8, 9 to 16). M = 9 is bucket 16, where the
heuristic returns 0, so the default equals `AITER_KSPLIT=1` there (74.4 vs 73.8 us), and forced split 2 is slower (78.3 us). The
`heuristic_ksplit` column in `ksplit-microbench.csv` was computed with the unpadded M and is therefore wrong for M that is not a power of two
(M = 3, 6, 9, 12 and so on); the timings are unaffected. `ksplit-shapes.csv` has the padded value.

**Patched-heuristic arm (Measured, same protocol, no MTP; `get_ksplit` returns 0 when `token * topk > 8`, i.e. split only in the M = 1
bucket; [`ksplit-patched-e2e.csv`](data/raw/moe-memset/ksplit-patched-e2e.csv)):** median TPOT c=1 +0.3%, c=2 -1.8%, c=4 -2.1%, c=8 -3.7%.
This is the clean rerun on the per-NAME-port `ab_seq.sh`: all 6 server logs show exactly 240 completion requests. An earlier run of the same arm
had two rounds with foreign requests on the server (330 and 348 against 240) and was discarded. The result matches the global-flag bound
(-1.3%, -1.9%, -2.6%), so the bound was not hiding a loss from turning off the M = 1 split. The patch was a bind-mounted
copy of the image's `fused_moe.py` with two added lines; no repository file carries it.

**Two more shapes (Measured, synthetic random FP8 weights, microbench as above, `ksplit-shapes.csv`, 132 rows).**
Per-call us, default (heuristic) vs `AITER_KSPLIT=1`:

| shape (E / top-k / inter) | M = 1 | M = 2 | M = 3-4 | M = 5-8 | M >= 9 |
|---|---|---|---|---|---|
| 256 / 8 / 512 (the model) | 31.6 vs 32.9 (split wins 4%) | 38.7 vs 36.6 | 49.4 vs 47.3 (M=4) | 74.3 vs 68.3 (M=8) | equal |
| 128 / 8 / 768 | 34.7 vs 32.7 | 42.9 vs 38.7 | 51.1 vs 46.7 (M=3), 59.0 vs 54.4 (M=4) | equal (M = 5-8: 59.4 vs 59.7 to 79.1 vs 77.8) | equal |
| 64 / 6 / 1408 | 39.8 vs 35.9 | 49.0 vs 44.2 | 58.3 vs 52.6 (M=3), 68.6 vs 61.5 (M=4) | equal | equal |

In both new shapes the default is slower than no split wherever it splits (M = 1 to 4, 6% to 10% at M = 1, 6% to 10% at M = 4), and equal where
the heuristic already returns 0. Forced split 2 and 4 are never better than no split on them. So the model's M = 1 win is the only cell in 33 where the
split helped.

**The 2x-inter hypothesis (hf-scout; checked by recomputing `get_ksplit` with `ceil(2 * inter / 128)` tiles, on the padded token count).**
It predicts the threshold correctly for the larger buckets: it turns the split off at bucket 8 for the model shape (matches M = 6, 8), at bucket 4 and 8 for the
other two shapes (matches M = 3, 4). It does **not** predict the smaller buckets: it still splits at bucket 1 and 2 on all three shapes and at bucket 4 on the model
shape, where no split wins in 6 of those 7 shape-by-bucket cells (the M = 1 win on the model shape is the exception). Cells where the unmodified heuristic
splits and no split wins by 2% or more: 12 of 33; with 2x inter: 6 of 33. So the undercount explains about half of the wrong cells and is a plausible cause
(Inferred: the arithmetic fits, no control isolates it). A rule that also fits the small buckets needs `tg_num` (2x inter) at most about 64 to split: that
rests on the single M = 1 cell of the model shape (tg 64 wins, 96 and 132 lose) and is **not established**.

**What this supports for an AITER change.** The two-line version (never split on gfx942 CK block-scale stage 1, or split only when the padded
`tg_num` with 2x inter is at most 64) is the one the data above cannot separate; "never split" is the simpler and is better or equal in 32 of 33 cells,
costing 4% at M = 1 on the model shape. Not tested: other CU counts (MI325X, MI355X), real weights (routing here is uniform random, which
maximizes distinct experts per token), MTP.

**Branch build check (Measured, task #39; ROCm/aiter#9383, open at the time of writing).** On a JIT build of current AITER main (preshuffled FP8 block-scale weights, same random-weight microbench,
two rounds, branch vs the same build with the two changed files reverted; [`ksplit-branch-ab.csv`](data/raw/moe-memset/ksplit-branch-ab.csv)) the rule
"no split at padded M >= 2" gives -5% to -8% at M = 2 to 8 on the model shape and -6% to -10% at M = 2 to 4 on the other two shapes; M = 1 and the
larger M are within about 2%. Relative L2 error against a float32 dequantized torch reference is 0.042 to 0.046 in both arms. The AITER branch gates the rule
on 304 CUs, the only count timed. The upstream op test `test_moe_2stage.py` flags every token count as failed at its `atol=0.01` on main and on the branch alike, so
it is not evidence. The unpushed commit and PR body live outside this repository.

**Low-tile shapes, after review (F60; Measured at `e369e2cc4` and an unpushed narrowing, dispatch of the pushed `639fa4be1` Observed).** The rule above over-reached: on shapes with
few stage-1 N tiles (inter 128/256) main picks split 8 at M = 2 to 4, and dropping it was 5% to 15% slower
([`ksplit-lowtile.csv`](data/raw/moe-memset/ksplit-lowtile.csv)). At D7168 dropping split 4 was 6.8% slower at M = 4
([`ksplit-lowtile-narrow.csv`](data/raw/moe-memset/ksplit-lowtile-narrow.csv)). The PR now drops only splits of 2-4 at
`model_dim` <= 4096; the model shape resolves as before.

**Correctness with real weights and GSM8K (task #46; aiter#9383 at `66783dfc8`).** The rule passes both checks: on the
model's own weights the branch is no less accurate than main, and GSM8K does not move beyond run-to-run noise.

*Single layer, real weights*
([`ksplit-correctness-realw.jsonl`](data/raw/moe-memset/ksplit-correctness-realw.jsonl), 240 rows). Setup:
- Weights: the checkpoint's FP8 expert weights of layers 0, 20 and 39, converted to E4M3FNUZ as vLLM does on gfx942 and
  preshuffled.
- Activations: MoE-input rows captured from the served model on 16 short prompts, 512 prefill and 512 decode rows per layer.
  The rows are not kept.
- Routing: softmax of the captured router logits, top-8, renormalized.
- Arms: the branch's JIT build against the same build with main's two Python files mounted over it, ABAB in one lease.
- Runs: 8 row draws per layer, source and M; each draw run 3 times per process.

The arms pick ksplit 8/4/2/2/0 (main) and 8/0/0/0/0 (branch) at M = 1, 2, 4, 8, 16, as each log shows. Results against an
fp32 dequantized reference:

| M | rel L2, branch / main (mean of 48 draws) | draws where branch is closer | branch vs main, rel L2 (median) | run-to-run, same arm (median) |
|---|---|---|---|---|
| 1 | 0.0303 / 0.0303 | 20 | 0.0045 | 0.0045 |
| 2 | 0.0304 / 0.0307 | 33 | 0.0126 | 0.0045 |
| 4 | 0.0311 / 0.0312 | 24 | 0.0134 | 0.0039 |
| 8 | 0.0300 / 0.0300 | 34 | 0.0128 | 0.0038 |
| 16 | 0.0298 / 0.0298 | 21 | 0.0035 | 0.0035 |

**Measured** (matched in time).
- The branch's error is at or below main's at every M.
- At M = 2 to 8 the split and non-split outputs differ by about 3x the run-to-run noise. That difference is still well
  below either arm's error against the reference.
- At M = 1 and 16 both arms run the same path, and the cross-arm difference equals the noise.
- The non-split path is nondeterministic too: its outputs differ between repeats at M = 16.
- Max abs error per draw is about the same in both arms (median 0.15-0.21 of the reference RMS). A few layer-39 rows
  with outlier inputs reach 2.6 in both arms.

*GSM8K* ([`ksplit-correctness-gsm8k.jsonl`](data/raw/moe-memset/ksplit-correctness-gsm8k.jsonl)). Setup:
- Harness: lm_eval 0.4.13, 5-shot, all 1,319 items, greedy, 16 concurrent requests.
- Serving: vLLM with `VLLM_ROCM_USE_AITER=1`, one GPU, order main, branch, branch, main.
- What ran: `main` is the image's AITER 0.1.29.post1 as shipped. `branch` mounts the image's `aiter/fused_moe.py` with
  the branch rule ported into it ([`fused_moe-branchrule-on-image.diff`](scripts/moe-ksplit/fused_moe-branchrule-on-image.diff)).
  That rule is the same condition and the same `q_type` argument. The AITER `main` build itself was not served.
- Checks: each server log shows 1,319 requests. In the branch logs, ksplit is 8 only for the M = 1 shape and 0 for every
  other shape.

| run | arm | strict | flexible |
|---|---|---|---|
| 0 | main | 0.8749 | 0.8522 |
| 1 | branch | 0.8719 | 0.8506 |
| 2 | branch | 0.8734 | 0.8590 |
| 3 | main | 0.8832 | 0.8575 |

**Measured** (matched in time).
- Pooled flexible: 0.8548 in both arms.
- Pooled strict: 0.8726 (branch) against 0.8791 (main). The two main runs alone differ by 0.0083.
- No pair of runs differs on McNemar: exact p ≥ 0.23 for every pair, within arm and across arms.
- The two main runs disagree on 129 items, the two branch runs on 144. Cross-arm pairs disagree on 121-146 items.
- About 10% of responses are byte-identical between any two runs, so serving at this concurrency is far from
  deterministic in either arm.

**Not established**: a quality difference smaller than about one point; this test cannot resolve one.

**End to end on the real branch code (Measured, task #47; aiter#9383 at `66783dfc8`, open at the time of writing).** The earlier serving
arm ported the rule into the image's AITER 0.1.29.post1. This one serves AITER `main` (`f3f7f029a`) itself: the repository's python package and its JIT
builds are mounted over the image's `aiter` with `PYTHONPATH`, and the `branch` arm differs from `main` by exactly the branch's two files
(`aiter/fused_moe.py`, `aiter/moev2/segments/defaults.py`). vLLM 0.35.0.dev (image `qwen4-gfx942`) runs with it, official FP8, TP1, `VLLM_ROCM_USE_AITER=1`, no MTP,
one GPU, one server at a time, order A B A B A B, `ab_seq.sh` with a unique port and container; each cell's server request count was checked by the script
([`ksplit-branch-e2e.csv`](data/raw/moe-memset/ksplit-branch-e2e.csv), 30 cells, 0 failed requests). Median of three, median TPOT:

| c | main ms | branch ms | change | per-pair changes |
|---|---|---|---|---|
| 1 | 4.503 | 4.508 | +0.1% | +0.1, +0.1, +0.9 |
| 2 | 5.271 | 5.178 | -1.8% | -2.0, -1.8, -1.4 |
| 4 | 6.273 | 6.147 | -2.0% | -1.3, -3.1, -2.0 |
| 8 | 8.135 | 7.930 | -2.5% | -2.4, -2.4, -2.5 |
| 16 (control) | 9.418 | 9.501 | +0.9% | -0.5, +0.8, +2.3 |

At c = 2, 4 and 8 the branch is faster in all three pairs. The patched-heuristic run on the image's AITER gave -1.8%, -2.1% and -3.7%; c = 2 and c = 4 agree, and c = 8
is smaller here (-2.5%, tight across pairs). c = 1 is unchanged, as the rule keeps the split at the single-token bucket. At c = 16, where the rule changes
nothing, the pair spread is -0.5% to +2.3%, which is the noise to read the other rows against. **Not established**: that the c = 8 difference between the two
setups comes from the AITER version rather than from run-to-run variation; a longer run was not made. The server logs confirm the mounted tree was imported in every
arm; whether `main` and `branch` took different ksplit values was not logged in this run and rests on the microbenchmark above.
