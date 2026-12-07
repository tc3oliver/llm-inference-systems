# Combined stack on MI300X: stock, AITER, wvSplitK branch, shared-expert FP8 fusion

**Status: pre-declared 2026-12-07 before any run; result added the same day. Gate: not met (c=1 -3.8% against >= 5%).** Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).

## Question

How much do this thread's runtime and checkpoint changes buy together, over the best stock setting? Does the stacked
model clear the line-B release gate?

## Arms

All arms run the same image (`vllm/vllm-openai-rocm:qwen4-gfx942`) as toolchain and dependencies. The served vLLM
Python and native code come from a full-build source tree mounted read-only and put first on `PYTHONPATH`. So the only
code difference between arms 1 and 2 is the wvSplitK branch.

| arm | checkpoint | vLLM tree | env |
|---|---|---|---|
| 0 | official FP8 (`4d35041f`) | upstream main `6e6d799e0a93` | `VLLM_ROCM_USE_AITER=0` |
| 1 | official FP8 | upstream main | `VLLM_ROCM_USE_AITER=1` |
| 2 | official FP8 | fork branch `rocm/gfx942-wvsplitk-6to16` at `b679d14d` | AITER on |
| 3 | variant S ([`shared-expert-fp8.md`](shared-expert-fp8.md)) | the same branch | AITER on, `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1` |

**Deviation from earlier pages:** those ran the image's own (fork-based) vLLM Python. Here every arm runs upstream main
Python, so absolute TPOT is not comparable with them; only ratios within this page are.

## Protocol

- **Timing:** one GPU per block, one server at a time, fresh server per arm and round. Arm order 0 1 2 3 / 3 2 1 0 /
  0 1 2 3 (3 rounds). [`scripts/combined-stack/stack_ab.sh`](scripts/combined-stack/stack_ab.sh).
  - Block `mtp0`: MTP off, `vllm bench serve` at c=1, 8 and 32. Random 1024 in / 256 out, `--ignore-eos`; 32, 64 and
    128 prompts; bench seed = round.
  - Block `mtp3`: MTP k=3, c=1, on a second GPU at the same time. Matched within its block, not across blocks.
  - `--max-num-seqs 64` in every arm.
- **Metrics:** median TPOT and output throughput per round. Per cell, the mean of the round medians and the arm ratios.
  Pairs are by round.
- **Quality, arm 3 only:**
  - KL against the official FP8 reference, the instrument of [`quality-instrument.md`](quality-instrument.md), with
    arm 1 (upstream main tree, official checkpoint) as the same-build control.
  - GSM8K with the harness of F27 (the repository's `evals.run`, n=400, seed 0, thinking off, max 1,024 tokens), arm 3
    against arm 1, one server at a time.
- **Stress (task #29 follow-up, not needed here):** none. The single-launch HC kernel was dropped.

## Pre-declared gate (from the task)

An HF model release on line B requires all of:
- arm 3 against arm 1: c=1 median TPOT gain >= 5% (MTP off);
- arm 3's KL delta against its same-build control (arm 1) inside the noise floor (about 0.015 to 0.017 for an unchanged
  checkpoint under a changed kernel path; [`quality-instrument.md`](quality-instrument.md));
- GSM8K not lower than arm 1 beyond its paired CI (McNemar on the paired items).

Expected from the parts, not a prediction to grade against: wvSplitK -1.3% (full build) plus shared-expert fusion
-2.8% is about -4%, below the 5% gate. If the stack lands there, the gate fails and the page says so.

## Result

**Gate not met.** Arm 3 against arm 1 at c=1, MTP off: **-3.8%** median TPOT (Measured), against the pre-declared
>= 5%. Quality is inside the floor on both instruments, so speed is the condition that fails. Data:
[`data/raw/combined-stack/`](data/raw/combined-stack/).

### Speed, MTP off (Measured, gpu block `mtp0`, 3 rounds, matched in time)

Median TPOT per round, ms; ratio = mean of rounds against arm 1.

| c | arm 0 (AITER off) | arm 1 (AITER on) | arm 2 (+ wvSplitK) | arm 3 (+ shared FP8 fusion) | arm 3 / arm 1 |
|---|---|---|---|---|---|
| 1 | 5.712 / 5.764 / 5.728 (1.251) | 4.589 / 4.584 / 4.579 | 4.530 / 4.523 / 4.544 (0.989) | 4.414 / 4.418 / 4.394 | **0.962** (3/3 rounds) |
| 8 | 8.611 / 8.695 / 8.631 (1.058) | 8.196 / 8.184 / 8.135 | 8.112 / 8.171 / 8.072 (0.994) | 7.898 / 7.860 / 7.860 | **0.963** (3/3) |
| 32 | 14.253 / 14.389 / 14.172 (1.121) | 12.851 / 12.700 / 12.648 | 12.792 / 12.839 / 12.556 (1.000) | 12.785 / 12.401 / 12.488 | 0.986 (3/3; ranges overlap) |

Output tok/s, arm 0 / 1 / 2 / 3: c=1 165.6 / 203.9 / 206.1 / 213.4; c=8 824.0 / 876.5 / 875.5 / 907.9; c=32
1902.1 / 2149.4 / 2153.7 / 2183.2.

- The step from arm 1 to arm 2 (wvSplitK only) is -1.1% at c=1. That reproduces the full-build e2e of
  [`wvsplitk-m8.md`](wvsplitk-m8.md) (-1.3%), this time on the final commit. At c=32 it is zero.
- The step from arm 2 to arm 3 (shared-expert FP8 plus fusion) is -2.7% at c=1 and -3.0% at c=8, in line with
  [`shared-expert-fp8.md`](shared-expert-fp8.md) (-2.8% / -3.0%) (**Derived**). The two gains add up roughly; this
  run shows no interaction between them, and none that would lift the total to 5%.
- AITER on against off is the largest lever here: arm 0 is 25% slower than arm 1 at c=1.

### Speed, MTP k=3, c=1 (Measured, block `mtp3`, same time, other GPU)

| arm | TPOT ms per round | ratio vs arm 1 | draft acceptance per server (Observed) |
|---|---|---|---|
| 0 | 3.927 / 4.136 / 3.444 | 1.102 | 39.3 / 38.5 / 41.8% |
| 1 | 3.536 / 3.232 / 3.678 | 1.000 | 39.3 / 41.6 / 35.1% |
| 2 | 3.010 / 3.161 / 3.379 | 0.914 | 48.1 / 43.6 / 34.3% |
| 3 | 3.298 / 3.181 / 3.545 | 0.960 | 36.1 / 44.0 / 40.2% |

**Not resolved.** The within-arm spread (up to 0.7 ms, about 20%) is larger than any arm difference. TPOT follows the
logged draft acceptance of each server, which varies from 34% to 48% for the same arm and the same prompts. So the
MTP block cannot rank arms 1-3. Arm 2 below arm 3 is not a finding. That acceptance varies with nondeterministic
numerics rather than with the arm is **Inferred** (consistent with the numbers; no control here isolated it). A
usable MTP comparison needs many more rounds, or a deterministic acceptance measure.

### Quality, arm 3 against arm 1 (Measured, one GPU, one after the other)

- **KL_64** against the official FP8 reference (`max_num_seqs` 1): arm 1 0.01785 (top-1 0.9089), arm 3 0.01866 (top-1
  0.9036). The delta is +0.0008, smaller than the spread of the floor arms in
  [`quality-instrument.md`](quality-instrument.md) (0.0148-0.0168). It matches F27 (0.01858 for variant S on the
  image's vLLM).
- **GSM8K** (n=400, paired): arm 1 0.9675 [0.945, 0.981], arm 3 0.9725 [0.951, 0.985]. Discordant 1 vs 3, exact
  McNemar p = 0.63. Not distinguishable.
- Quality was measured for arm 3 only. Arm 2's wvSplitK path is checked bitwise and against `F.linear` in its tests,
  not with KL.

### Decision input for line B

- The stack's c=1 gain is -3.8%, which misses the 5% gate. On this evidence the stacked model is not a line-B release.
- The checkpoint part of the stack, variant S, accounts for about 2.7 of the 3.8 points. The rest is runtime (the
  wvSplitK PR) and needs no model release to reach users.
- Not established: whether MTP k=3 changes the ranking (block unresolved, above); long-context and thinking-mode quality;
  behaviour on images other than `qwen4-gfx942`.
