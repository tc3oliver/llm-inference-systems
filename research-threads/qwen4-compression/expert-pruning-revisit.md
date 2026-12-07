# Expert pruning revisited: which of the earlier failures were the method's, and which the runtime's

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

## Predeclared POC (not run; needs the lead's go for a GPU slot)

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

