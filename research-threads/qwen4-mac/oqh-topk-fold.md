# Do the oQh top-k fold and the activation fold close the decode gap to oQ4e?

**Status (2026-12-09): graded 2026-12-08, negative for candidate 1 (1.51% at 1K, 1.13% at 8K, under the 3% bar); candidate 2 (activation fold) failed bit-identity and was not measured; the folds with MTP on were not run. The decode gap to oQ4e stays unexplained, and nothing here is pending.**

Predeclaration, written 2026-12-05 before any run of either fold build. Nothing here was run. Revised the same day, before any
run, to grade at the program's 3% bar and to measure both candidates together.

## Question

After the shared-expert fold, `oqh-residual-gap.md` left oQ4h-hc8 about 0.4 ms per step behind
oQ4e, and the fold gained nothing. A read of the fork code (**Inferred**, no trace) put the
cause on the dependency chain, not on launch count: the oQh one-token block runs router gemv,
softmax + top-k, paired gate/up, `act_split_had`, down+combine (five deep), while the
affine block selects inside its gate+up launch and runs three deep. The rotation and the
shared-expert launches only need the plain input and should overlap the router and top-k, which
would explain why folding five launches off that side changed nothing.

The change under test removes one level from that chain. Fork branch `perf/qwen4-oqh-topk-fold`,
commit `f59c846f`, one commit on `ef61171b` (the shared-expert fold). The paired gate/up launch
also selects the experts: threadgroups with `z == 0` store each row's experts and scores for the
down launch, and every simdgroup of the others recomputes the selection of its pair from the
router logits with `softmax_topk_row`'s arithmetic, as the affine plan's gate+up launch does.
It folds for one token and for verify windows of at most three rows (`_TOPK_FOLD_MAX_ROWS`); the
16-row window path keeps its routing launch. `OMLX_OQH_TOPK_FOLD=0` turns it off.

Candidate 2, fork commit `0ebc2d51` on top of `f59c846f`, removes the next level. The down launch of a
grouped oQh block with a folded shared expert reads the paired gate | up rows and runs the SwiGLU,
the sign multiply, the 128 or 256 Walsh-Hadamard transform and the single rounding itself, in
threadgroup memory, with the arithmetic of `oqh_act` (`act_split_had`). The chain drops to router
gemv, paired gate/up with top-k, down+combine (three deep, as the affine block). Every down
threadgroup recomputes the activation of its rows, so the launch does more arithmetic per
threadgroup (**Inferred** cost, not measured). It applies at the same row counts as the top-k fold
(one token, windows of at most three rows). `OMLX_OQH_ACT_FOLD=0` turns it off.


## Validity check, before any served run

The fork's bit-identity tests must pass on Metal first, each fold against its own switch off and
against the composed block: top-k fold for gate bits 3 and 4, group 32, 64 and 128, bf16 and fp16;
activation fold for down bits 4 and 5, rotation block 128 and 256, bf16 and fp16; one token and
verify windows of 2, 3, 4 and 16 rows. They were written and not yet run when this was predeclared.
(A unit test is an implementation check, not a measurement.)

- Both pass: the measured arm is candidate 1 + 2 combined, graded below. Candidate 1 alone is a
  secondary arm.
- Candidate 2 fails bit-identity: it is dropped and not measured. The topic is candidate 1 alone,
  graded against the same rule.
- Candidate 1 fails bit-identity: the run does not start.

## Arms

Builds on the same machine, `scripts/oqh-fusion-pair.sh`, three rounds of
`config/04-model-pair-grid.yaml` (1K/8K/32K, cold, MTP off, offload off, thinking off), build order
rotating each round:

- **base**: `ef61171b`.
- **fold12** (primary): `0ebc2d51`, both folds.
- **fold1** (secondary): `0ebc2d51` run with `OMLX_OQH_ACT_FOLD=0`, which is candidate 1 alone.

Models: oQ4h-hc8 and oQ4e on every build, the oQ4e rows being the neutrality control. The build is
in `model_revision`; `server_git_sha` names the commit.

## Metric and reading rule

Decode tok/s, median of the three rounds per cell, oQ4h-hc8, at 1K and 8K. The decision is the
gain in decode tok/s, fold12 over base. The gain in ms per step (1000 / tok/s) is reported with it
and does not decide.

- **Positive.** fold12 gains at least 3% of decode tok/s at both 1K and 8K.
- **Negative.** fold12 gains less than 3% at either length. That includes a loss. A negative
  result says the dependency chain was not the cost, and the next candidate is a kernel-time term
  (5-bit down, `oqh-residual-gap.md` E2).
- fold1 against base is graded by the same 3% and reported as a secondary arm. It does not change
  the primary verdict. If candidate 2 failed bit-identity, fold1 is the only arm and carries the
  verdict.
- **Run is invalid** if oQ4e moves by more than 3% between the builds, if the oQ4h-hc8 output token
  counts differ across builds in any pair, or if the base arm differs from the earlier `ef61171b`
  rows by more than 3% in the same cell. An invalid run is recorded as invalid and rerun once; a
  second invalid run ends the topic with no verdict.
- The 32K cell is run by the config and reported only; it does not enter the verdict.
- Spread across rounds is reported with the median; a gain smaller than the round-to-round spread
  of the base arm is not called positive.

## What this does not answer

Not whether the folds help with MTP on (they apply at three rows or fewer, so
`config/05-mtp1-build-pair.yaml` would be a second run), not end-to-end output identity (the run
records keep no completion text), and not which of the two candidates carries a gain in fold12:
only the fold1 arm separates them.

## Outcome, 2026-12-05 and 2026-12-08

**2026-12-05: not run.** The queue's test step failed on a missing test dependency (the fold worktree's environment had no
pytest, so the bit-identity tests never executed), and the program stopped before a rerun.

**2026-12-08: rerun, candidate 1 only, with deviations from the predeclaration.**

Deviations, in order. The test counts below are **Observed** from pytest runs in the unpushed fork worktree; the pytest
output is not stored in this repository, so they cannot be re-derived from `data/`.

1. **Candidate 2 failed bit-identity and was dropped**, as the predeclaration says it is. With pytest installed, the fold
   worktree's test file on `0ebc2d51` (both folds): 23 of 121 failed. By test: 4 `fused_oqh_decode_matches_the_composed_body`
   (a stale call-count assertion, see 3), 6 `fused_oqh_formats_are_bit_identical`, 4 `act_fold_is_bit_identical`,
   5 `topk_fold_is_bit_identical`, 4 `verify_window_rows_match`. The failures were stable over three runs and the other
   19 are failed bit-equality assertions in the cases shown (not each one inspected). The same file passed 99 of 99 on the base `ef61171b` and had 4 failures on `f59c846f`. The
   cause of the `0ebc2d51` failures was not investigated.
2. **The fold1 arm is a different build from the one predeclared.** The predeclared fold1 was `0ebc2d51` with
   `OMLX_OQH_ACT_FOLD=0`; that build fails candidate 1's own tests too, so it was not used. Candidate 1 was run as `f59c846f`
   plus one test-only commit, `f8f35738` (branch `perf/qwen4-oqh-topk-fold-c1`, unpushed). The runtime code is `f59c846f`'s.
3. **The 4 failing assertions on `f59c846f` were updated.** They counted calls of `routed_decode`; with the fold, one-token
   decode reaches the same fused launches through `routed_decode_logits`, which runs the same down launch. The test now counts
   either entry point. Read from the code, not measured: the served decode path calls `routed_decode_logits` when the fold
   applies. After the change the whole file passes, 112 of 112. The arms below are base `ef61171b` against `f8f35738`.

Rows: [`data/raw/oqh-topk-fold/`](data/raw/oqh-topk-fold/), 36 rows, 256 output tokens in every row. Decode tok/s, median of three rounds.

| cell | base | fold1 | gain | base spread | ms per step, base to fold1 |
|---|---:|---:|---:|---|---|
| oQ4h-hc8 1K | 112.34 | 114.03 | +1.51% | 110.63 to 113.01 | 8.902 to 8.770 |
| oQ4h-hc8 8K | 101.38 | 102.53 | +1.13% | 101.28 to 101.57 | 9.864 to 9.753 |
| oQ4h-hc8 32K (reported only) | 100.62 | 101.60 | +0.98% | 100.58 to 100.68 | 9.939 to 9.842 |
| oQ4e 1K (control) | 117.60 | 117.81 | +0.18% | 117.55 to 117.94 | |
| oQ4e 8K (control) | 105.41 | 105.20 | -0.20% | 105.11 to 105.50 | |

**Validity (Measured).** oQ4e moved by at most 0.2% between builds; output token counts are 256 on every row; the base arm is
within 0.5% of the earlier `ef61171b` rows in all three cells (112.84, 101.26 and 100.37 against 112.34, 101.38 and 100.62). The
run is valid.

**Verdict: negative for candidate 1.** The gain is 1.51% at 1K and 1.13% at 8K, under the 3% bar at both lengths, and the 1K gain is
smaller than the base arm's own round-to-round spread (2.1% of the median). The fold1 build is faster than base in every
oQ4h-hc8 cell, by about 0.1 ms per step (1.1% to 1.5%). That is not noise: the oQ4e control moved about 0.02 ms (+0.18% and
-0.20%), and at 8K the oQ4h-hc8 gain of 1.13% is outside the base arm's 0.28% spread (at 1K it is inside the 2.1% spread). So the
result is a small gain that fails the 3% bar. The dependency chain is not shown to account for the 0.4 ms gap to oQ4e, and a partial
contribution (about a quarter of the gap) is not excluded. Per the reading rule, the next candidate is a kernel-time term (5-bit
down, `oqh-residual-gap.md` E2).

**Not established:** anything about candidate 2 (not measured), the folds with MTP on, and why `0ebc2d51` fails bit-identity. The
fork branches are unpushed.
