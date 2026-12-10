# Program: the best balanced quantization of Qwen4-35B-A3B-Uncensored for Apple Silicon

Written 2026-12-10, after the stock-runtime result (FINDINGS section 9) and before any run described here. It sets the goal, the scope
and the rules shared by all work lines. Each line writes its own predeclaration before its first run; `RUNPLAN.md` keeps the earlier ones.

## Change on 2026-12-11

The owner withdrew all further benchmarking of other people's checkpoints, before any such run under this program. The baseline is our own
oQ4e with the `c93e56b` MTP head; its planned backbone formats match the published dsif2012 oQ4e tensor for tensor. Results already recorded against
published builds stand, and no new claim against them is made. The sections below are edited to match.

## Goal

Publish one fully validated model: the best balance of quality, speed, memory and size found here. It need not beat every published build
on every axis. It must pass the quality, compatibility, licence and integrity checks, and its card states where it wins, where it loses,
whom it suits and which runtime it needs. The name follows the final recipe. This replaces the earlier condition that a release needs an
advantage. The hc8 build and all its results are kept.

Also wanted: a kernel change that can go upstream, and a kernel-aware mixed-precision method that can be reused on other models. The
model release does not wait for any pull request.

## Starting facts

- On unpatched upstream `546aa681` at MTP depth 2, our oQ4h-hc8 is 3.5% faster than the published oQ4h and 9.9% slower than the published
  oQ4e; its KL is lower than oQ4e's and not separable from oQ4h's (FINDINGS sections 1 and 9).
- Missing routed-expert fusion is the main known cause. Disabling fusion for oQ4e recovered 83 to 93% of the gap
  (`../qwen4-mac/decode-fusion-control.md`). The pull request, #5998, closes 60 to 72% of it with MTP off
  (`../qwen4-mac/oqh-fusion-fix.md`). These are different measurements; the second is what the patch delivers.
- #6000 is merged and all published level-4 builds keep the hyper-connection tensors at 8 bits: hc8 is not specific to this work.
- The official MTP head was updated twice, `e45bb95` (2026-12-07) and `c93e56b` (2026-12-08). Our builds carry the second.
- Native DFlash for Qwen4 (#5941, #6059) is in v0.8.6rc1 and not in v0.8.5. #6260 (4-bit group-64 draft by default, narrowed vocabulary
  scoring) is in main only. Upstream main pairs its Splash engine with a different DFlash2 draft than RadixArk's.

## Factors

| factor | levels |
|---|---|
| runtime | v0.8.5 (primary, what the release is judged on), v0.8.6rc1, upstream main at one pinned sha, the same main plus rebased #5998 |
| decoding | autoregressive; MTP depth 1, 2, 3; DFlash2 where the runtime has it |
| checkpoint | our oQ4e (baseline), our hc8 (oQh reference), mixed-precision candidates |
| prompts | code, English, Traditional Chinese, tool calling |
| context | 1K, 8K, 32K, 128K |
| concurrent requests | 1, 2, 4, 8 |

Held fixed and recorded per run: model and draft revision, MTP head, PLE residency, KV-cache settings, sampling, memory guard.
Recorded: TTFT, prefill, decode, TPOT, accepted tokens per step, draft and verify latency, peak physical memory, size on disk. A metric the
runtime does not report is null.

No full Cartesian product. Stage 1 screens one factor at a time from a base cell (v0.8.5, depth 2, 1K, one request) with few prompts.
Stage 2 runs complete tests only on combinations that stage 1 keeps. Screening numbers support no claim. Fresh prompts are used whenever a
result decides something.

Correctness comes before speed for every speculative mode: greedy output against autoregressive output of the same checkpoint and
runtime, token by token. A divergence is examined and classified (numerical tie or defect) before its speed is reported.

## Quality

- KL is always labelled: full-vocabulary KL, or the top-64-plus-tail lower bound used so far. Both are computed for the candidates and
  the baseline, with paired 95% intervals.
- Calibration, selection and final evaluation use disjoint data. Plans are chosen on the selection set only. The final set is scored once.
- Tasks: coding, reasoning, tool calling, vision, long context, over-refusal on benign requests, safety regression.
- Calibration size (128, 512, 1024 samples) is tested as its own factor.

## Selecting the release

Judged on v0.8.5, with the same MTP head in every arm.

1. Eligible: no clear regression on any task set against our oQ4e, loads and runs text, tools, images and MTP on v0.8.5,
   and files verified against their checksums.
2. Among eligible candidates of matched size (within 1% of our oQ4e), those not slower than oQ4e by more than 3% (lower bound of
   the paired ratio above 0.97) with autoregressive decoding and at depth 2 are preferred.
3. Of these, the lowest full-vocabulary KL on the selection set. If the top two are not separable, the faster one; if that is not separable
   either, the simpler recipe.
4. A larger candidate replaces it only if its gain in KL is at least as large, relative to its extra bytes, as the best matched-size step
   found, and it still fits a 64 GB machine at 128K context. The card then compares it as a larger model.
5. Fallback if no mixed-precision plan qualifies: our oQ4e with the new head, with the card crediting the official MTP update for
   the speed gain measured between the two heads on identical weights.

## When to stop searching

Stop after two consecutive rounds of candidates in which the best one improves neither KL by 3% nor decode speed by 2% over the best so
far, or when the next round would cost more than a day of GPU time without a measured reason to expect more than that. Then select,
validate, review and publish. The number of plans tried is reported.

## Shared machine

One GPU. Every GPU job and every CPU-heavy job runs under one shared lock, so a timed run never overlaps another line's work. Failed and
void runs stay in `data/` and are labelled.
