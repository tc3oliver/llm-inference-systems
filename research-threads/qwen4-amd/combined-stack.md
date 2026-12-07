# Combined stack on MI300X: stock, AITER, wvSplitK branch, shared-expert FP8 fusion

**Status: pre-declared 2026-12-07, before any run.** Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).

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

Pending.
