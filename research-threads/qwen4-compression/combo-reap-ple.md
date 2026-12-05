# Does expert pruning stack with the 2-bit PLE table, and does pruning survive a task-level check?

Written 2026-12-06, before the combination arm was built or any task score of a pruned arm was taken. Nothing here
was run except the size arithmetic from adapter figures already recorded.

## Question

`reap-pruning.md` graded P19 (oQ4h-hc8 with 48 of 256 routed experts removed per layer) **mixed** against
oQ3.5h-hc8: mean KL 0.0502 vs 0.0630 at 31.78 vs 31.82 GB, but a worse `tool_json` p99. `ple-precision.md` found the
2-bit n-gram table (PLE2) cheap in KL for 5.1 GB. The two savings come from different tensors (routed experts 18.1 GB
and the table 12.8 GB of oQ4h-hc8), so they could add. Two questions:

1. **Combination.** Is P19 + PLE2 better than the published lower tier oQ3.5h-hc8-ple2 (26.70 GB, mean KL 0.0712)
   at the same size?
2. **Task level.** The pruning literature says pruning fails by hard errors that KL understates (tool JSON, runaway
   generation). Does P19, or the combination, lose on tool use, GSM8K or runaway rate against its unpruned control?

## Arms

| arm | construction | size (Derived, then adapter) |
|---|---|---|
| P19 | `reap-pruning.md` P19, built | 31.783 GB (adapter, recorded) |
| P19+PLE2 | P19 with the n-gram table requantized to 2 bit, group 32, affine, from the BF16 source (`scripts/requant_tensors.py`, the PLE2 recipe) | 31.783 - 5.12 = 26.66 GB |
| control A | oQ3.5h-hc8 | 31.82 GB |
| control B | oQ3.5h-hc8-ple2 | 26.70 GB |

5.12 GB is the measured PLE2 saving on oQ4h-hc8 (35.18 to 30.06). The MTP head of the pruned arms is unpruned
(`reap-pruning.md`), so no arm here is read with MTP.

## Measurements

- **Size.** `tools/optkit/adapter.py` stored bytes of the built arm.
- **Quality.** `tools.quant_kl score`, same 32,704 positions and BF16 reference as every row so far. Reported pooled, per
  category, and **pooled without wikitext** (the token-weighted mean over code, prose and tool_json), because the
  saliency calibration also drew on wikitext and paragraph overlap was not checked.
- **Task level.** `evals.run --tasks tools,gsm8k --n 200 --seed 0 --no-thinking`, greedy, max 2,048 new tokens, all
  four arms (P19, P19+PLE2, control A, control B) served by one research server in one session, so each pair is
  matched in time. Per arm: tools score, tools name-correct share, GSM8K score, and the **runaway share**, the share of
  all 400 samples that used the full 2,048-token budget. Wilson intervals are reported; at n = 200 a difference under
  about 5 points is below resolution (`ple-precision.md`).

## The rules, fixed before the run

**Combination counts** if all hold: stored size is at most 26.70 x 1.005 = 26.83 GB, **and** pooled mean KL is below
0.0712 x 0.97 = 0.0691 (more than 3% under control B). Reported beside it, not part of the rule: the `tool_json`
p99 and the pooled-without-wikitext KL. If the arm meets size and KL but its pooled-without-wikitext KL is not also
more than 3% under control B's, the verdict is **mixed**, because the win then rests on the category that
calibration may have seen.

**Task-level pass**, per pruned arm against its own control (P19 vs A, P19+PLE2 vs B): tools score no more than 0.05
below the control's, GSM8K no more than 0.05 below, **and** runaway share no more than 0.03 above. All three. Failing
any one is a task-level **failure** of that arm, and the failing metric is named. A pass means this task set sees no
loss; it does not clear tool use in general.

If the combination counts on KL and also passes the task rule it is a candidate for a release gate (a separate
predeclaration); no release is implied here.

## Not established by this design

Long-context and multi-turn tool use (`tools_long`), vision, HumanEval and decode speed are not measured. A pruned
arm cannot serve MTP, so any speed comparison against the MTP-served controls would be unfair and is not made. The
saliency scores come from oQ4e and are applied to oQ4h-hc8 (Inferred to transfer, `reap-pruning.md`). One seed, one
calibration mix, one run per arm.
