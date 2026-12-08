# Does expert pruning stack with the 2-bit PLE table, and does pruning survive a task-level check?

**Status (2026-12-07): Closed 2026-12-06 as a release candidate (P19+PLE2 fails decode speed, MTP head did not load, vision lower). The pruning question was reopened and re-measured in [`expert-pruning-revisit.md`](expert-pruning-revisit.md), which supersedes this file's next-step wording; reap12m+PLE2 was not built.**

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

## Amendment, 2026-12-06 (before any task-level result was recorded)

The first attempt at the P19 `tools` task stopped at sample 31: the server answered HTTP 500 "Model output contains an
unrecoverable tool call" and the eval runner aborted the task. That is the failure mode the pruning literature
warns about, so it is data, not an infrastructure fault. The first run's rows are kept as
`data/evals/evals-Qwen4-35B-A3B-oQ4h-hc8-reap19-combo-aborted-run1.jsonl` (31 tools samples, then the abort; its
GSM8K ran fully: 0.965). The `tools` task now scores such a response as a failed sample (score 0, name-correct 0,
`malformed_tool_call` 1) instead of aborting, and every arm is rerun in one session. Each arm's malformed count is
reported beside its tools score. The rule above is unchanged: a malformed response lowers the tools score, and the
runaway share still counts samples that used the full token budget.

## Not established by this design

Long-context and multi-turn tool use (`tools_long`), vision, HumanEval and decode speed are not measured. A pruned
arm cannot serve MTP, so any speed comparison against the MTP-served controls would be unfair and is not made. The
saliency scores come from oQ4e and are applied to oQ4h-hc8 (Inferred to transfer, `reap-pruning.md`). One seed, one
calibration mix, one run per arm.

## Result: combination, quality and size

Recorded 2026-12-06. Source: `data/quality/kl-oq4h-hc8-reap19-ple2.jsonl` against the recorded `kl-oq3.5h-hc8-ple2.jsonl`
(control B) and `kl-oq4h-hc8-reap19.jsonl`. Size is an adapter measurement. The task-level result is recorded
separately below when it exists.

| arm | stored GB | pooled KL | pooled without wikitext | top-1 | p99 | tool_json mean | tool_json p99 | wikitext mean |
|---|---|---|---|---|---|---|---|---|
| oQ3.5h-hc8-ple2 (control B) | 26.70 | 0.0712 | 0.0352 | 0.822 | 0.983 | 0.0322 | 0.456 | 0.1791 |
| P19+PLE2 | 26.66 | 0.0590 | 0.0305 | 0.848 | 0.785 | 0.0312 | 0.575 | 0.1446 |
| P19 (for scale) | 31.78 | 0.0502 | 0.0260 | 0.854 | 0.637 | 0.0200 | 0.310 | 0.1229 |

- **The combination counts.** Size 26.66 GB is under the 26.83 GB limit, and pooled mean KL is 17% under control B's
  (0.0590 vs 0.0712; the bar was 3%). Without wikitext the margin is 13% (0.0305 vs 0.0352), still over 3%, so the
  win does not rest on the category calibration may have seen, and the verdict is not "mixed".
- Against its own unpruned counterpart the two savings do not simply add: P19 costs 0.022 KL over oQ4h-hc8 and PLE2
  costs 0.014 on it; together the arm sits 0.031 above oQ4h-hc8 (0.0590 vs 0.0282), less than the sum (0.036).
  That is one pair of rows, not an interaction estimate.
- Reported beside the rule: the combination's `tool_json` p99 is 0.575 against control B's 0.456 (26% worse), and its
  `tool_json` mean is about equal (0.0312 vs 0.0322). The tail is where pruning was already worse in
  `reap-pruning.md`.

## Result: task level

Recorded 2026-12-06. Sources: the four `data/evals/evals-*-combo.jsonl` files, one server session, MTP off, greedy,
n = 200 per task. Intervals are Wilson 95%. Runaway share = samples that used the full 2,048-token budget, over all 400.

| arm | tools | tools [95% interval] | malformed tool calls | tools name-correct | GSM8K | runaway share |
|---|---|---|---|---|---|---|
| oQ3.5h-hc8 (control A) | 0.920 | [0.874, 0.950] | 0 | 0.925 | 0.980 | 0 |
| P19 | 0.870 | [0.816, 0.910] | 1 | 0.870 | 0.965 | 0 |
| oQ3.5h-hc8-ple2 (control B) | 0.920 | [0.874, 0.950] | 0 | 0.925 | 0.970 | 0 |
| P19+PLE2 | 0.880 | [0.828, 0.918] | 0 | 0.890 | 0.965 | 0 |

- **P19 vs control A: passes, at the edge.** Tools is exactly 0.050 below (174 vs 184 correct of 200), which the rule
  allows ("no more than 0.05"); GSM8K is 0.015 below; runaway is 0 for both. Read the tools drop as the largest
  difference in the table, with overlapping intervals.
- **P19+PLE2 vs control B: passes.** Tools 0.040 below, GSM8K 0.005 below, runaway 0 for both.
- **Malformed tool calls: one, P19 only, tools sample 31** (the response the server rejected with HTTP 500, the same
  sample that ended the first run, as expected from greedy decoding). The other three arms have none. One event
  cannot show a rate; it is the failure mode the literature names, seen once.
- No arm hit the token budget on any sample, so no runaway generation occurred in any arm on these tasks.
- **What this does not show.** A difference under about 5 points at n = 200 is below resolution, and the tools gap
  sits at that limit for both pruned arms (both lower than their controls). That the rule is passed means this task
  set sees no loss beyond the allowed margin; it does not mean pruning is free on tool use. Long-context and
  multi-turn tool use (`tools_long`), vision and HumanEval were not run.

## Outcome

- **Combination arm P19+PLE2: counts** on size (26.66 GB) and pooled KL (17% below oQ3.5h-hc8-ple2, 13% without
  wikitext), and **passes** the task-level rule against its control, with its `tool_json` p99 and the tools gap as stated
  costs. Against the same-size control it is a better quality point by KL; whether it is better for use is not
  established by these tasks.
- **P19 alone: passes** the task-level rule against oQ3.5h-hc8 at the edge, after `reap-pruning.md` graded its KL
  mixed (worse `tool_json` p99).
- No release is implied; a release would need its own gates.

## Amendment, 2026-12-06: release-decision gates for P19+PLE2 (written before any of these cells ran)

Purpose: data for the owner's decision on whether a pruned 26.7 GB checkpoint is worth releasing. Nothing is published
by this step. The gates are those of `ple-precision.md` ("Release gates for the two 2-bit-table checkpoints"), with
the pair P19+PLE2 (`Qwen4-35B-A3B-oQ4h-hc8-reap19-ple2`) against oQ3.5h-hc8-ple2, one research server, one session,
MTP off for the quality tasks. A third arm (uniform-GDN PLE2) was not built when this was written and is not included.

1. **Speed**, `config/ple-precision-speed.yaml` (1K/8K/32K cold, MTP off and MTP fixed depth 1), three rounds, arm
   order rotating each round (matched in time). Pass, same as gate 1: at every cell the pruned arm's median decode
   tok/s is at least 0.95 of oQ3.5h-hc8-ple2's, median TTFT at most 1.05 of it, and median MTP accept rate within
   0.05. **MTP on the pruned arm is checked first** with the 1K MTP cell alone: the pruned checkpoint keeps the
   256-expert MTP head while its config says 192 experts, so it may fail to load or to run. If it fails, the MTP
   cells are not run for either arm, the failure is reported as the MTP result (a pruned checkpoint that cannot serve
   MTP loses the 1.2x-class decode path the published checkpoints have), and the gate is graded on the MTP-off cells
   only, which is stated as a partial pass at best.
2. **Long-context multi-turn tool use**, `tools_long`, 25 cases x 4 turns, 32K context, greedy, thinking off.
   Pass: pruned score >= control score - 0.05, no-parsable-call share <= control share + 0.03, control score >= 0.70
   (else uninformative). A server-rejected malformed tool call counts as a turn with no parsable call.
3. **Vision**, `evals.run --tasks vision --n 60 --seed 0`. Reported with its Wilson interval, not a pass/fail gate: at
   n = 60 an interval spans about 25 points, so only a collapse would show.

Not part of the gates: KL (graded above), SSD-offload, and anything about the model's behaviour outside these tasks.

## Result: release-decision gates (2026-12-06)

Sources: `data/speed/gate-reap19-ple2.jsonl` and `gate-reap-control-oQ3.5h-hc8-ple2.jsonl`; `data/evals/toolslong-*-gates.jsonl`
and `vision-*-gates.jsonl`. One research-server session, so the pair is matched in time. Control is oQ3.5h-hc8-ple2.

**What the MTP probe showed.** The pruned checkpoint does not load with MTP on. The server refused with HTTP 409:
"Expected shape (208, 2048) but received shape (256, 2048) for parameter mtp.layers.0.mlp.gate.weight". (The 208 is
the 256 minus 48 experts the config now declares; the MTP head still holds 256.) With MTP off it loads and serves, as
all other rows show. So P19+PLE2 as built cannot serve MTP at all. Fixing it means pruning the MTP head's own
experts, which was never scored (the saliency pass tapped the 40 main layers only); not attempted. The MTP cells were
therefore not run for either arm.

**Gate 1, speed (MTP off only), medians of 3 rounds, pruned / control, ratio.**

| cell | TTFT s | decode tok/s |
|---|---|---|
| 1K | 0.703 / 0.709 (0.990) | 94.7 / 107.7 (0.879) |
| 8K | 4.968 / 4.980 (0.998) | 88.4 / 97.3 (0.909) |
| 32K | 20.055 / 20.016 (1.002) | 86.6 / 98.5 (0.879) |

- **Fail.** The gate needs decode >= 0.95 of the control; all three cells are 0.88 to 0.91. TTFT is at parity. The MTP
  part cannot be graded, because MTP does not run. Measured.
- Context, from rows recorded in an earlier session and not matched in time with these: the unpruned oQ4h-hc8
  decodes 99.5 / 93.4 / 90.6 against oQ3.5h-hc8's 106.6 / 102.4 / 98.4 (ratio 0.93 / 0.91 / 0.92). So most of the
  gap resembles the 4-bit-versus-3.5-bit expert difference, not something pruning added; pruning removes experts from
  storage but the router still reads 8 per token, so no decode gain was expected. That reading is Inferred; the
  pruned arm's decode is also about 5% under the unpruned oQ4h-hc8's earlier rows (94.7 vs 99.5 at 1K), which no
  control here isolates.

**Gate 2, `tools_long`** (25 cases x 4 turns, about 57K-token prompts, 100 scored turns per arm).

| arm | score [Wilson 95%] | no parsable call | turn 1 / 2 / 3 / 4 |
|---|---|---|---|
| P19+PLE2 | 0.950 [0.888, 0.978] | 0.02 | 0.80 / 1.00 / 1.00 / 1.00 |
| oQ3.5h-hc8-ple2 | 0.990 [0.946, 0.998] | 0.00 | 0.96 / 1.00 / 1.00 / 1.00 |

- **Pass.** Score is 0.040 below the control's (the allowance is 0.05), the no-parsable-call share is 0.02 above it
  (the allowance is 0.03), and the control scores above 0.70. Both margins are close to their limits, and all five of
  the pruned arm's misses are turn 1, where the filler is uncached; the two unparsable turns are in that group.
  The intervals overlap, and the gate cannot resolve under about 7 points.

**Vision (reported, not a gate).**

| arm | score [Wilson 95%] | count | number | colour |
|---|---|---|---|---|
| P19+PLE2 | 0.700 [0.575, 0.801] | 0.50 | 0.60 | 1.00 |
| oQ3.5h-hc8-ple2 | 0.833 [0.720, 0.907] | 0.90 | 0.60 | 1.00 |

- The pruned arm is 13 points lower, almost all in the counting sub-task (0.50 vs 0.90, 20 samples each). The
  intervals overlap, so this is not a resolved loss at n = 60, but it is the largest single drop in this thread. The
  saliency calibration saw only text; that image-token routing is among the experts removed is **Inferred**, with no
  control that isolates it.

## Outcome for the owner's decision

- **P19+PLE2 as built does not clear the PLE2 release gates.** Gate 1 fails on decode speed (0.88 to 0.91 of the
  control) and the checkpoint cannot serve MTP at all; gate 2 passes narrowly. Vision is lower by 13 points
  (unresolved at n = 60). Against that, it is 0.04 GB smaller than the control, and its KL is 17% lower
  (`## Result: combination`) with a worse `tool_json` tail.
- What would have to change for it to be worth releasing: a pruned MTP head, and a decode speed that matches the
  control, which this thread has no route to (decode reads 8 experts per token whatever the expert count).
- Not measured: a vision check with image-aware calibration, the MTP head pruned, and the uniform-GDN arm (not built).

**Decision (2026-12-06): the pruned 26.7 GB checkpoint is not a release candidate.** Speed fails, MTP does not
load, and vision is lower.

## Correction and a code-read on the decode gap (source read only, no run)

- **Correction.** The amendment above says the pruned arm's config declares 192 experts. P19 prunes 48 of 256, so it
  declares **208** (192 is P25, which was not carried forward); the load error quoted above shows 208.
- **What the source shows (Observed in code, research fork `46a31ded`).** Qwen4's MoE layer is the mlx-vlm
  `Qwen3_5MoeSparseMoeBlock` (`omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:4814`).
  The fork wraps that class so decode uses a fused router top-k and a fused combine
  (`omlx/patches/qwen35_moe_router.py:779-799`), and the routed-decode patch wraps the same router-fused class
  (`omlx/patches/qwen35_moe_routed_decode.py:1009-1025`). Both take the fused path only when
  `router_eligible(x, num_experts)` holds, which requires `num_experts % 32 == 0`
  (`omlx/patches/qwen35_moe_router.py:690-698`). 256 and 192 satisfy it; **208 does not** (208 = 6.5 x 32), so every
  MoE layer of the P19 arms would fall back to the unfused softmax, top-k and sum.
- **Inferred, not established.** That fallback is a mechanism consistent with the pruned arm decoding below its
  unpruned base despite storing fewer experts. No run here toggled it: an arm with the same expert count rounded to a
  multiple of 32 (for example 192 kept, i.e. P25) decoded against P19 would isolate it, and was not built for speed. How
  much of the 0.88 to 0.91 gap against the control it explains is **cause not established**: most of that gap also
  appears between the unpruned oQ4h-hc8 and oQ3.5h-hc8 (above).

