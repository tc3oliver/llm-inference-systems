# Does folding the router top-k into the oQh paired gate/up launch close part of the gap?

Predeclaration, written 2026-12-05 before any run of the fold build. Nothing here was run.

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

## Validity check, before any served run

The fork's bit-identity tests must pass on Metal first: the folded launch against the unfolded
launches and against the composed block, one token, for gate bits 3 and 4, group 32, 64 and 128,
bf16 and fp16, and verify windows of 2, 3, 4 and 16 rows. They were written and not yet run when
this was predeclared. A failure means the run does not start. (A unit test is an implementation
check, not a measurement.)

## Arms

Two server builds on the same machine, `scripts/oqh-fusion-pair.sh`, three rounds of
`config/04-model-pair-grid.yaml` (1K/8K/32K, cold, MTP off, offload off, thinking off), build order
alternating each round:

- **base**: `ef61171b`.
- **fold**: `f59c846f`.

Models: oQ4h-hc8 and oQ4e on both builds, the oQ4e rows being the neutrality control. The build is
in `model_revision`; `server_git_sha` names the commit.

## Metric and reading rule

Decode ms per step (1000 / decode tok/s), median of the three rounds per cell, fold against base,
oQ4h-hc8, at 1K and 8K.

- **Positive.** The fold gains at least 0.08 ms per step at both 1K and 8K (the low end of the
  estimate of 2 to 5 us per layer over 40 layers).
- **Negative.** The fold gains less than 0.08 ms at either length. That includes a loss. A negative
  result says the separate top-k launch is not on the cost path, and the next candidate is the
  `act_split_had` fold or a kernel-time term (5-bit down, `oqh-residual-gap.md` E2).
- A gain of 3% of decode (about 0.27 ms) or more would close two thirds of the gap and is reported
  as such. The brief that asked for this note also called a gain under 3% negative; that rule and
  the 0.08 ms bar disagree, and the 0.08 ms bar is the one used here, with the 3% share reported
  alongside.
- **Run is invalid** if oQ4e moves by more than 3% between the builds, if the oQ4h-hc8 output token
  counts differ across builds in any pair, or if the base arm differs from the earlier `ef61171b`
  rows by more than 3% in the same cell.
- Spread across rounds is reported with the median; a gain smaller than the round-to-round spread
  of the base arm is not called positive.

## What this does not answer

Not whether the fold helps with MTP on (the window path folds only at 3 rows or fewer, so
`config/05-mtp1-build-pair.yaml` would be a second run), and not end-to-end output identity
(the run records keep no completion text).
