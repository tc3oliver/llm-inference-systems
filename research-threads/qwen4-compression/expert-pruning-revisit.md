# Expert pruning revisited: which of the earlier failures were the method's, and which the runtime's

**Status (2026-12-07): Pruning stays not closed as a method, but the 2026-12-07 reap12m quality gate (224 experts, 32.92 GB) was not killed on tools (0.950 against 0.950) and did not beat the size-nearest PLE3 build on KL (0.0383 against 0.0325). Build directories are removed. reap12m+PLE2 is not built.**

Written 2026-12-07 from the recorded data and the research fork's source (fork commit `46a31ded`, paths below are
repo-relative to that fork). Nothing was run for this note. It does not repeat what already has solid evidence: P25 loses
to the same-size lower-bit control on KL, and merging fails its predeclared gate (`reap-pruning.md`, `expert-merging.md`).

## Verdict

Pruning is **not closed**. Of the four things that sank P19+PLE2 as a release candidate (`combo-reap-ple.md`), two come
from the runtime or a missing config key, one from the calibration text, and one is structural.

| Failure | Cause | Fixable? | Label |
|---|---|---|---|
| Decode 0.88 to 0.91 of the control | Part of it: 208 experts is not a multiple of 32, which switches the fused router off. Most of it: 4-bit versus 3.5-bit experts, already present between the unpruned pair | The router part, yes: keep 192 or 224. The bit-width part, no: it is not pruning's | Inferred (source); speed not isolated |
| MTP head does not load | `num_experts` was set to 208 and `mtp_num_experts` was left unset, so the 256-expert head was built with 208 | Yes, one config key; untested | Inferred (source) |
| Vision 13 points lower | Saliency was calibrated on text only | Image-token calibration; untested | Inferred |
| No decode saving from pruning | A token still reads 8 experts whatever their count | No | Derived |

The last row is why pruning can only ever be a size and KL tier argument, never a speed one: its case is the 26.7 GB tier
where it beat the lower-bit build on KL (Measured, `combo-reap-ple.md`).

## 1. Which expert counts the runtime accepts

- **Weights and kernels in general: any count.** The expert tensors are stacked with the expert count as the leading
  axis; the MoE block builds its router and `switch_mlp` from `args.num_experts` alone
  (`mlx_vlm/models/qwen3_5_moe/language.py:22-27`, package-relative). A 208-expert checkpoint loaded strictly on CPU and
  served every eval (Observed, `combo-reap-ple.md`), so the gather path and the oQh composed path take 208.
- **Router renormalization needs nothing extra.** The block takes the softmax over the kept experts, picks the top 8, then
  divides by their sum when `norm_topk_prob` is true (`mlx_vlm/models/qwen3_5_moe/language.py:36-44`), which it is for this
  architecture. Removing a router row therefore renormalizes by construction; a token whose top 8 contained no pruned
  expert gets identical combine weights (Derived from the code).
- **The fused router needs a multiple of 32.** `router_eligible` requires `num_experts % 32 == 0`
  (`omlx/patches/qwen35_moe_router.py:690-698`), because each lane owns `NE / 32` experts
  (`omlx/patches/qwen35_moe_router.py:131,190,308`). The fork wraps the MoE block Qwen4 uses with this path
  (`omlx/patches/qwen35_moe_router.py:779-799`; block instantiated at
  `omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:4814`), so 192, 224 and 256 stay
  fused and 208 falls back to the unfused chain. P19 was 208 (Inferred).
- **Affine checkpoints have a stricter rule.** The folded softmax and top-k of the routed-decode path needs
  `NE % 128 == 0` and `NE <= 4096` (`omlx/patches/qwen35_moe_router.py:515-526`, used at
  `omlx/patches/qwen35_moe_routed_decode.py:846-850`), which 256 meets and 192 and 224 do not. That path also requires an
  affine `QuantizedSwitchLinear` (`omlx/patches/qwen35_moe_routed_decode.py:684-700`), so it does not apply to the oQh
  checkpoints this thread pruned. The recipes row says "multiple of 32"; that holds for oQh and is not enough for oQ4e-type
  arms (Inferred from source; no affine pruned arm was run).
- **Per-layer different counts need a small runtime patch.** Every decoder layer builds its MoE block from one shared
  config (`omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:4814`), so the fork cannot
  load layers with different counts today. The router wrapper reads `self.num_experts` per block
  (`omlx/patches/qwen35_moe_router.py:784`), so the fused path itself would follow a per-layer count; the checkpoint
  rewrite is the same slice of `tools/optkit/prune_experts.py`, which today requires equal-length lists and writes one
  `num_experts`, so it would also need a per-layer count in the config. The patch belongs in the fork, not here.

## 2. The MTP head

- It has **its own 256 experts and router**: `mtp.layers.0.mlp.gate.weight` is `[256, 2048]` and its `switch_mlp`
  tensors have a 256-expert leading axis (header read, Observed), built by `Qwen4ExpMTPModule`
  (`omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:5012-5075`).
- **The expert count of the head is a separate config key.** `mtp_num_experts` overrides `num_experts` for the head
  (`.../qwen4_exp/language.py:5042-5046`, field at `.../qwen4_exp/config.py:65`, used again when stacking weights at
  `.../qwen4_exp/qwen4_exp.py:307-310`). The published checkpoints omit it, so it falls back to `num_experts`. The pruned
  build set `num_experts` to 208 and left it unset, which is exactly the shape error measured ("Expected shape (208, 2048)
  but received shape (256, 2048)", `combo-reap-ple.md`). Setting `mtp_num_experts: 256` in the pruned config should load
  the head unpruned. **Inferred from source; not tried.**
- **Accept rate with a pruned trunk: no data.** The head drafts from the trunk's hidden state and the trunk verifies, so
  pruning the trunk changes both the state the head reads and the tokens it is checked against. Nothing here measured the
  accept rate of any pruned arm; the effect is **not established**.

## 3. Uniform versus sensitivity-weighted counts

Every pruned arm so far removed the same number of experts from every layer (48 of 256). The data to ask whether that
mattered exists:

- Per-layer MoE-block sensitivity (`data/raw/layer-sensitivity/full-oq4h.jsonl`, `moe` rows, KL with that layer's MoE output
  zeroed minus the base): minimum 0.0193, median 0.0332, maximum 0.2970, a 15x spread across layers (Derived).
- Per-layer share of routing-weighted output norm that the lowest-n experts carry (`data/raw/expert-saliency/`): at n = 48 a
  median 0.7% and at most 1.5% of the layer's total (Derived); small everywhere, but the layers differ.
- A **proxy**, loss_l(n) = (layer sensitivity) x (removed share at n), summed over layers, is 0.0138 for uniform 48. With
  counts restricted to 32 or 64 pruned per layer (so E stays at 224 or 192, both multiples of 32), the same 1,920 pruned
  experts spread by lowest marginal proxy cost give 0.0111, **0.80 of uniform**; free integer counts give 0.71 (counts from
  4 to 85). This is **Inferred, arithmetic over two measured tables under an assumed linear, additive model**; whole-MoE-block
  skip sensitivity is not the sensitivity to losing a few weak experts, and the proxy was not checked against any measured
  pruned arm. It says only that the room exists, up to a fifth of the proxy loss at equal bytes.
- So "the negative was uniform pruning" is a **live, untested** explanation for part of P19's KL cost over oQ4h-hc8 (0.0502
  vs 0.0282), not an established one.

## Predeclared POC (not run; needed the owner's go for a GPU slot)

Question: is the 208-expert fallback a real part of the decode gap, and does the MTP key restore the head?

Arms, all from the published oQ4h-hc8 with the existing saliency scores and no re-scoring (CPU builds, about 5 minutes each,
about 31 GB each on the data volume; the P19 build already exists):
- **Base**: unpruned oQ4h-hc8.
- **P19m**: the existing 208-expert build with `mtp_num_experts: 256` added to its config.
- **P12.5m**: 32 of 256 pruned per layer (224 experts, lowest saliency, Super Experts kept), same added key.

Cells (research server, port 8011, one session, arm order rotating over 3 rounds, matched in time): 1K and 8K cold, 256 new
tokens, MTP off and MTP fixed depth 1, as `config/ple-precision-speed.yaml`. About 20 minutes plus three model loads.

Reading rules, fixed before any run:
1. **Load check first.** If P19m with MTP on does not load, stop and report: the `mtp_num_experts` reading is wrong.
2. **Kill the router-fallback cause** if, MTP off, P12.5m's median decode is not more than 1.03 x P19m's at both 1K and 8K.
   Then the `% 32` condition is not what slows P19, and the note says "cause not established".
3. **Support it** only if P12.5m is also within 0.97 to 1.03 of Base at both lengths; if P12.5m is faster than P19m but still
   below 0.97 of Base, the condition is part of the cause and something else remains.
4. **MTP accept rate** of P19m and P12.5m is reported against Base. Not a kill: a drop of more than 0.10 below Base's rate is
   recorded as a negative for pruning-with-MTP.

A pass of rule 3 supports one narrow claim, about a runtime condition, on one build; it says nothing about quality.

## Not established

Whether non-uniform counts lower the real KL, any pruned arm's MTP accept rate, whether image-aware calibration fixes the
vision drop, and anything on an affine (oQ4e-type) pruned arm.

## Rule 1, first probe (2026-12-07)

Before the speed rounds, one cell of the POC ran: P19m (208 experts, `mtp_num_experts: 256` added to the config) with
MTP fixed depth 1, 1K cold prompt, 256 output tokens (`data` row not yet copied into the repository). **It loaded and
generated**, where the same build without the key failed to load in `combo-reap-ple.md`. That supports the missing-key
reading of the MTP failure (Observed, one cell). The MTP counters in that row are odd and are not read as a result: 24
tokens drafted and 24 accepted over 46 cycles for 256 output tokens, at 230 tok/s decode, which is well above the 147 tok/s
the unpruned arm reached with MTP at 1K in an earlier session. One cell, no repeat, no unpruned arm beside it, so neither
the accept rate nor the speed says anything about MTP on a pruned trunk; rule 4's accept-rate comparison still waits on
the matched rounds. The speed rounds did not run in that job: a script error (an unbound shell variable) ended it after the
probe, and it is rerun after the fix.

## POC result (2026-12-07)

One server session, three rotated rounds, all 36 cells completed (`data/speed/pruning-poc-*.jsonl`). Medians of three, decode
tok/s, ratio to the unpruned base in brackets. P19m is the 208-expert build, P12.5m the 224-expert one, both with
`mtp_num_experts: 256`.

| cell | base | P19m (208) | P12.5m (224) | 224 / 208 |
|---|---|---|---|---|
| 1K, MTP off | 100.5 | 97.4 (0.970) | 101.0 (1.006) | 1.037 |
| 8K, MTP off | 94.6 | 91.4 (0.966) | 94.3 (0.997) | 1.032 |
| 1K, MTP 1 | 141.8 | 229.3 (1.616) | 144.1 (1.016) | 0.628 |
| 8K, MTP 1 | 125.7 | 122.6 (0.975) | 127.0 (1.010) | 1.036 |

MTP accept rate (median of the three rounds), base / P19m / P12.5m: 1K 0.905 / 1.000 / 0.902; 8K 0.864 / 0.880 / 0.876.
TTFT is at parity in every cell (within 1.5%).

**Rules, as written.**
1. **Passed** (the probe loaded and ran; the same 208-expert build failed to load without the key).
2. **Not killed.** MTP off, P12.5m is 1.037x P19m at 1K and 1.032x at 8K, above 1.03 at both. The 8K margin is two thousandths
   and the three rounds are tight (P19m 91.4, 91.3, 91.4 against P12.5m 94.7, 94.3, 94.1, which do not overlap), but it is
   three rounds on one build.
3. **Met.** P12.5m is 1.006x and 0.997x of the unpruned base at 1K and 8K, inside 0.97 to 1.03. P19m is 0.970 and 0.966, at
   and just under the lower edge.
4. **No negative.** Neither pruned arm's accept rate falls below the base's (it is higher or within 0.02 in every cell), so
   the 0.10 drop that would count against pruning-with-MTP did not occur. This is a speed-run accept rate on code
   prompts, not a quality measure.

**What it supports (Measured, narrow).** On this build a 224-expert pruned oQ4h-hc8 decodes at the unpruned arm's speed, MTP
off and on, and a 208-expert one decodes 3% to 3.7% slower MTP off. That fits the `% 32` router condition
(`omlx/patches/qwen35_moe_router.py:696`), which 208 fails and 224 meets; it does not isolate it, because the two arms also differ in
expert count and in which experts were removed (Inferred). Pruning 12.5% of experts did not slow decode and, as expected,
did not speed it either: the pruned arm reads 8 experts per token like the base.

**An anomaly, not a result.** P19m at 1K with MTP 1 decodes at 229 tok/s (1.62x the base) with an accept rate of exactly
1.000 in all three rounds (229.6, 229.3, 228.4), and its draft counters stay at 24 drafted for 256 output tokens. It
is not seen at 8K or on the 224-expert arm. A speed that high with perfect acceptance is what a degenerate, repeating
continuation would give a drafter, but the outputs were not recorded, so that is a guess. It is **not** read as a speed
gain, and the cause is not established.

**Not established.** Quality of the 224-expert arm (no KL, task or vision score was taken), whether the 208-to-224 gap is
the router condition, and the cause of the 1K MTP anomaly.

**Cleanup.** The P19m directory was removed (only its hard links; the original 208-expert build and its PLE2 variant are
untouched). The 224-expert build is kept, because its arm met rule 3.

## Quality gate for the 224-expert arm (predeclared 2026-12-07, before any quality number of this arm exists)

Arm: `oQ4h-hc8-reap12m`, 32 of 256 routed experts pruned per layer from the existing saliency plan (224 kept, Super Experts
protected), MTP head at 256 experts. **Stored size 32.916 GB (30.7 GiB, adapter, Measured)**: about 2.9 GB larger than
oQ4h-hc8-ple2 (30.06 GB, 28.0 GiB), the arm named as the bar, so the size-nearest published comparator is oQ4h-hc8-ple3
(32.62 GB, mean KL 0.0325, top-1 0.8683). Both are read.

One GPU job, one session. Order: KL first, then tools. Measurements:
- **KL**: `tools.quant_kl score` against the BF16 cache, same 32,704 positions; mean, p99, top-1, per category, and pooled
  without wikitext (the calibration overlap caveat of `reap-pruning.md`).
- **Tools**: `evals.run --tasks tools --n 200 --seed 0 --no-thinking`, MTP off, oQ4h-hc8 (base) and reap12m in the same
  server session, so the pair is matched in time. Wilson 95% intervals; the malformed-tool-call count is reported.

Rules, fixed now:
1. **Kill**: if reap12m's tools Wilson upper bound is below the base's score in this session, stop and report.
2. **Matters** (the arm is worth a follow-up): not killed, **and** mean KL below 0.0315 (more than 3% under ple3's 0.0325, the
   size-nearest comparator), **and** the same holds without wikitext against ple3's without-wikitext KL (computed from the
   recorded rows). Beating ple2 (0.0423) alone is not enough: ple2 is 2.9 GB smaller, so being better than it at a larger
   size is not a point on the frontier.
3. Tools is also reported against ple2's recorded 0.950 and ple3's recorded score, which were scored in earlier sessions and
   are not matched in time; no rule rests on that comparison.

If it passes rule 2, the follow-up would be reap12m with the 2-bit table. That arm is not built here.

**Repetition check for the P19m anomaly** (same session, before the tools run): P19m and the unpruned base, 1K cold prompt,
MTP depth 1, three requests each, outputs recorded to a sidecar file outside the repository and never committed. The
check is a repeated-n-gram share per output (the fraction of 4-grams that occurred earlier in the same output) and whether
two outputs are identical; only these two numbers are reported, no text. A P19m share above 0.5 with the base below 0.2 would
read as degenerate repetition; anything else leaves the cause not established.


## Result: reap12m quality gate (2026-12-07)

One GPU job, one research-server session, KL first, then tools. **Verdict: not killed, but it does not matter.** reap12m
(224 experts, stored size 32.92 GB = 30.7 GiB) passes the kill rule and fails the "matters" rule on KL.
Rows: [`data/quality/kl-oq4h-hc8-reap12m.jsonl`](data/quality/kl-oq4h-hc8-reap12m.jsonl),
[`data/evals/tools-oQ4h-hc8-base-reap12gate.jsonl`](data/evals/tools-oQ4h-hc8-base-reap12gate.jsonl),
[`data/evals/tools-oQ4h-hc8-reap12m-gate.jsonl`](data/evals/tools-oQ4h-hc8-reap12m-gate.jsonl).

**KL against the BF16 cache (Measured, 32,704 positions):**

| arm | size GB | mean KL | top-1 | code | prose | tool_json | wikitext | mean without wikitext |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reap12m | 32.92 | 0.03834 | 0.8576 | 0.00866 | 0.03338 | 0.01508 | 0.09624 | 0.01904 |
| ple3 (recorded) | 32.62 | 0.03251 | 0.8683 | 0.00802 | 0.02360 | 0.01524 | 0.08319 | 0.01562 |
| ple2 (recorded) | 30.06 | 0.04225 | 0.8624 | 0.00898 | 0.02572 | 0.02731 | 0.10699 | 0.02067 |

The three non-wikitext categories have equal position counts (8,176), so the pooled figure is their plain mean (Derived).
reap12m's mean KL is 0.0383, above the 0.0315 threshold, and its without-wikitext KL is above ple3's, so rule 2 fails on both
conditions. It is worse than ple3 in every category except tool_json (0.01508 against 0.01524, a difference far inside what
the tool can resolve) and is 18% higher overall at 0.9% larger size. Against ple2 it is lower (0.0383 against 0.0423) but 2.9 GB larger, which
the predeclaration said is not a frontier point.

**Tools, n=200, seed 0, no thinking, MTP off, same session (Measured):** base oQ4h-hc8 0.950 (Wilson 0.910 to 0.973),
reap12m 0.950 (0.910 to 0.973); malformed tool calls 0 and 0. The upper bound of reap12m is not below the base's score, so
rule 1 does not kill. Recorded earlier scores (ple2 0.950; not matched in time) are the same. Tools cannot separate the arms
at this n; a null difference here is not evidence of equal quality given the KL gap above.

**Repetition check on the P19m 1K MTP anomaly (Measured, 3 requests each, text kept outside the repository):** repeated
4-gram share 0.160 for P19m and 0.147 for the base, identical across the three requests of each arm (greedy). That is far
from the predeclared degenerate reading (P19m above 0.5 with the base below 0.2), so **repetition is not the explanation**.
Decode speed was 227 to 231 tok/s with MTP accept rate 1.000 for P19m, against 141 to 142 tok/s and 0.905 for the base. The cause
of the accept rate of 1.000 remains **Not established**; a follow-up below checked that the accepted drafts are real; one possibility not tested is that the pruned model's draft head
agrees with its backbone more often because the output is more predictable, which would need a controlled comparison.

**Not established:** that pruning cannot help at other counts or with recovery training; one build per count, one session.
reap12m+PLE2 was not built, per the rule.

**Follow-up, MTP on against MTP off (2026-12-07, Measured, same session, 3 greedy 1K requests per setting, text outside the
repository):** for P19m the output hash is identical with MTP off and with MTP depth 1 in all three requests (256 output
tokens each, no differing position), and the same holds for the unpruned base. So the accept rate of 1.000 is not skipped
verification: MTP-on reproduced the MTP-off output exactly. P19m decoded at 96 to 97 tok/s with MTP off and 226 to 231 with MTP
on (2.4 times); the base 100 to 101 and 140 to 142 (1.4 times). Why P19m's drafts are accepted every time on this prompt
stays **Not established**; one prompt, one seed, so no runtime issue is drafted. The P19m build was removed.
