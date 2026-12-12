# Decode batching profile: why aggregate decode does not scale with batch

Written 2026-12-12. Runtime: upstream `main` at `5872dbca` plus #5998 (`base-next`, see `base-next.md`). Model Qwen4-35B-A3B
oQ4e with the embedded MTP head, PLE resident. One M4 Max 64 GB, other jobs serialised around each run by the GPU queue.

Question: server TPOT rises from about 8 ms at one row to about 90 ms at eight, so aggregate decode does not grow with batch.
Is that the decode step itself, and if it is, what is the floor and what is the excess?

## Method

In-process, no HTTP: the real `BatchGenerator` with the Lightning MTP loop, driven directly. Prompts are distinct slices of
this repository's markdown (4K or 32K tokens per row), prefill finishes before the timed window, 24 warm-up tokens per row are
discarded, then 64 to 320 tokens per row are timed. Greedy sampling. MTP depth is fixed per process (0 = MTP off). Every
cell records active/peak/cache memory and swap-in/out pages over the timed window. Module costs are measured by ablation (a
module returns zeros) because a device sync around each module inflates the step 3 to 4 times and the fused MTP verify path
bypasses module calls. Ablating MoE first makes the other ablations clean: with no MoE, a changed hidden state cannot change
routing. Scripts: `scripts/decode_prof.py`.

## Result 1: the decode step does not explain the server number (Measured)

Aggregate and per-row time per token, 4K context, one run per cell:

| rows | MTP off tok/s | TPOT ms | depth 1 tok/s | depth 2 tok/s | depth 2 TPOT ms |
|---|---|---|---|---|---|
| 1 | 82.5 | 12.1 | 101.9 | 110.3 | 9.1 |
| 2 | 145.1 | 13.8 | 155.7 | 143.9 | 13.9 |
| 4 | 209.9 | 19.1 | 220.7 | 193.5 | 20.7 |
| 8 | 304.0 | 26.3 | 277.7 | 240.2 | 33.3 |

Decode alone gains 3.7 times in aggregate from one to eight rows with MTP off; TPOT grows 2.2 times (12 to 26 ms), not
11 times. At 32K context (rows 1, 2, 4): MTP off 63.2, 141.6, 204.2 tok/s; depth 2 68.5, 116.2, 135.9 tok/s. So the server's
aggregate falling with concurrency (44.7 tok/s at one slot to 24.6 at eight, agent-shared) is not produced by the batched
decode step; it comes from what surrounds it (prefill interleaved with decode, admission, prefix restore), which the scheduler
timeline (task 108) covers. **Not established** here: how much of the server gap each of those causes.

## Result 2: MTP depth 2 loses to MTP off once rows are added (Measured)

Depth 2 against MTP off, aggregate: 4K 1.34x at one row, 0.99x at two, 0.92x at four, 0.79x at eight; 32K 1.08x at one row,
0.82x at two, 0.67x at four. The batched cycle at eight rows and depth 2 takes about 72 ms for 2.2 tokens per row, against
26 ms for one ordinary step: the verify forward alone is 27.5 ms per emitted token-row of the 33.1 ms TPOT (83%); drafting,
rollback and host work are the other 17% (stage timers around the cycle functions, host wall time, so approximate).
Depth 1 is better than depth 2 but still 0.91x at eight rows.

Cause in code (**Observed**): `_batch_policy_for_next` gave a model loaded with `mtp_fixed_depth` a `BatchPolicy(fixed=True)`, whose
`needs_standard` and `should_park` are always False. The adaptive policy already scores expected tokens per ms against ordinary
decode and parks on a loss; a fixed depth opted every cohort out of it.

POC (branch `fix/mtp-batch-fixed-depth-park`): `fixed=False` for a fixed chain depth, so the depth is the ceiling and the policy
calibrates, lowers the depth, and parks. In-process aggregate tok/s, one run per cell, 320 tokens per row:

| context | rows | MTP off | fixed depth 2 | with the change |
|---|---|---|---|---|
| 4K | 2 | 145.1 | 143.9 | 157.0 |
| 4K | 4 | 209.9 | 193.5 | 209.9 |
| 4K | 8 | 304.0 | 240.2 | 286.9 |
| 32K | 2 | 141.6 | 116.2 | 131.5 |
| 32K | 4 | 204.2 | 135.9 | 191.4 |

The change recovers most of the loss (+19% at 4K x 8, +41% at 32K x 4) and does not reach MTP off at 8 rows (0.94x) and long
context (0.92x to 0.94x): calibration and probing steps cost something. Serving-level result: see the end of this file.

## Result 3: where the step grows from 1 to 8 rows, MTP off, 4K (Measured by ablation, Derived)

| ms per token-row step | 1 row | 2 | 4 | 8 | growth 1 to 8 |
|---|---|---|---|---|---|
| total | 12.08 | 13.79 | 19.04 | 26.33 | +14.2 |
| MoE (total minus MoE ablated) | 3.75 | 4.61 | 7.25 | 11.64 | +7.9 (56%) |
| GDN (30 layers) | 3.64 | 4.14 | 5.00 | 6.96 | +3.3 (23%) |
| PLE | 0.34 | 0.12 | 0.05 | 0.07 | about 0 |
| rest: hyper-connections, QSA attention (2.0 ms at one row), lm head, sampling, host | 4.69 | 5.04 | 6.79 | 7.73 | +3.0 (21%) |

Unique experts per layer touched by one step (router recomputed from the real layer inputs, mean over layers and steps and
random row subsets): 8.0, 15.2, 27.5, 46.9 for 1, 2, 4, 8 rows. Eight rows touch 5.9 times the experts of one row, not 8.

## Result 4: bandwidth floor and implementation excess (Derived)

Checkpoint bytes: routed experts 18.57 GB over 40 x 256 experts = 1.81 MB per expert; non-expert, non-PLE weights 1.92 GB; LM
head 0.41 GB. MoE weight bytes per step, union x 1.81 MB x 40 layers: 0.58, 1.10, 1.99, 3.40 GB for 1, 2, 4, 8 rows. Against
the measured MoE time that is an effective 155, 239, 274, 292 GB/s of the 546 GB/s peak (28% to 53%); the floor at peak
bandwidth is 1.1, 2.0, 3.6, 6.2 ms. GDN recurrent state is 32 x 128 x 128 fp32 = 2.1 MB per layer per row, read and written:
0.13 GB per row per step, about 1.0 GB at eight rows, 1.9 ms at peak against 3.3 ms of measured growth.

Reading: the growth from 1 to 8 rows (+14.2 ms) has an inherent part, the extra expert and state bytes, of about 5.1 + 1.9 =
7 ms at peak bandwidth (about 10 ms at 70% of peak), and an excess of 4 to 7 ms. MoE at eight rows runs at 53% of peak, so the
excess there is bounded by roughly 3 ms (11%); GDN state traffic is within a factor 1.7 of its floor. An implementation fix
for the step itself is worth at most about 10% at eight rows and none of it is a kernel already identified; the larger and
cheaper gain is not running MTP verification when it costs more than it returns (Result 2). One row is launch-bound, not
bandwidth-bound: 12.1 ms against a 5 ms bandwidth floor.

## Syncs and memory (Observed)

`mx.eval` plus `mx.async_eval` calls per decode step, counted by wrapping both: 20 for ordinary decode at every row count; the
batched MTP cycle 19; the single-row MTP cycle 9 to 11. `.item()` and `.tolist()` host reads were not counted. Memory over the
timed windows: active 33 to 37 GB, peak at most 38.2 GB, swap-out 0 pages, swap-in at most 10.4K pages (40 MB, 32K x 4 depth
2): memory pressure does not explain any cell here.

## Not established

Server-level share of prefill interleaving, admission and prefix restore in the 8 to 90 ms TPOT; whether a depth-1
default or row-count rule beats the measuring policy at long context; the 32K x 8 cells (the harness crashed at generator
close and they were not rerun); a per-kernel GPU capture of GDN and QSA; numbers at 128K.

## Serving-level result (Measured, one run per arm, matched in time)

Three servers on the same seed and scenarios, run back to back with up to eight concurrent requests: C current build (fixed depth
2), A with the park change, O MTP off. Goodput tok/s (aggregate in brackets):

| scenario | C | A | O |
|---|---|---|---|
| agent-shared | 14.0 (24.2) | 12.9 (25.6) | 11.5 (26.2) |
| sustained-mixed | 34.8 (38.3) | 34.8 (36.6) | 37.7 (41.2) |

Differences are inside what one run per arm can resolve, and the ranking of C, A and O flips between the two scenarios. These
workloads spend most of their time in prefill (scheduler timeline, task 108), so a decode policy moves them by a few percent at
most. **Not established**: any serving gain or loss from the change; its measured benefit is the in-process decode result above.

## Upstream outcome (2026-12-13)

The fixed-depth parking change was opened as jundot/omlx#6382 and then closed by us after a source review.

1. **Existing setting covers batches (source).** With `mtp_adaptive_max_depth: 2` and no fixed depth, multi-row cohorts already get a non-fixed `BatchPolicy` (`_batch_policy_for_next`). That policy calibrates ordinary decode, lowers the depth and parks MTP, which is the same batch behaviour as the change.
2. **The setting differs only on single rows (source).** A single row gets a per-sequence `_DepthController` that picks depth 1..2. Under `mtp_fixed_depth` no controller runs (`batch_generator.py`, `if depth > 1 and not _mtp_depth_fixed(...)`).
3. **The change broke the documented contract.** `mtp_fixed_depth` is documented as "draft exactly this many tokens every cycle, with no adaptive controller", and the change applied to every chain-MTP model sharing the batch generator, not only Qwen4.
4. **No serving gain.** Serving goodput did not separate the arms (`mtp-adapt-{C,A,O}`), so the need for a mode with fixed depth on one row and adaptive batches is not established.

Production keeps `mtp_fixed_depth: 2`.

**Not measured:** fixed depth 2 against adaptive ceiling 2 on single-row decode with oQ4e. The nearest data is on oQ4h-hc8 against fixed depth 1, where adaptive ceiling 2 was −1.9% on prose and +4.7% on code (`../qwen4-mac/mtp-tuning.md`).
