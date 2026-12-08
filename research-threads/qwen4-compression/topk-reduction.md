# Does routing fewer experts per token buy decode speed at a lower KL cost than a lower-bit checkpoint?

**Status (2026-12-07): Closed 2026-12-06: no k-reduced arm counts (MTP-off gains of 1.6% to 3.9% at 5.1 times the KL; the four MTP-on passes are an artefact of the rule). Nothing running.**

Written 2026-12-05, before any k-reduced arm was run. Nothing here was run except the source read.

## Question

`data/raw/expert-stats/oq4e-seed0.jsonl` (Observed): the router has 256 experts and picks 8 per token, with
`norm_topk_prob` false. The 8th pick carries about 9.5% of the top-8 weight (absolute weight about 0.008).
Routed experts are 51% of stored bytes and decode reads 8 of them per layer per token, so fewer picks could cut
decode bytes. Does a k-reduced arm of oQ4h-hc8 or oQ4e (k = 7, 6, 5) beat moving to a lower-bit pure quantization,
oQ3.5h-hc8, on speed and KL together?

**Correction, 2026-12-06 (dated; the paragraph above is left as written).** `norm_topk_prob` is not false: `config.json` omits
it and the qwen4_exp config class defaults it to true, so the model renormalizes the top-8 weights. The 8th pick's
combine weight averages about 0.096 of the top-8 weight, and "about 0.008" was the raw softmax probability. The
expert-stats data were rerun with the flag read from the loaded block (7368b1e); the share of the top-8 weight, 9.5%, is
unchanged. The k-arm KL and speed results below ran the model's own code and are not affected.

## What the research oMLX does with k (source read, read-only; Observed in code)

- `num_experts_per_tok` is read from `config.json` into the MoE block as `top_k`
  (`mlx_vlm/models/qwen3_5_moe/language.py`: `self.top_k = args.num_experts_per_tok`); a config copy with the
  edit is enough. The MTP drafter's MoE reads the same config value, so it also routes k experts in a k-reduced
  arm (Inferred from the shared config; the arm labels say so).
- The fused routed-decode patch (`omlx/patches/qwen35_moe_routed_decode.py`, `TOP_KS = (8, 10)`) builds its plan
  only when `block.top_k in TOP_KS`. **Every k below 8 loses the fused decode path on affine checkpoints** (oQ4e).
  Read against `decode-fusion-control.md` (qwen4-mac): oQh layers already run the composed block on this build,
  so oQ4h-hc8 has no fusion to lose and is the clean speed arm. For oQ4e a k-reduced arm is compared with a
  fusion-off k=8 arm (the existing `no-routed-decode` hook), not only with stock k=8.
- The oQh expert kernels take `indices.shape[-1]` as their width (`omlx/oqh/runtime.py`); whether every k runs
  without error is checked by the first cell of each arm. A failing arm is reported as failed, not dropped.
- This is the research build (`46a31ded`), not the production release. Whether a result transfers to the
  production build's fused oQh kernels is Not established.

## Arms

All arms are config copies: weights are symlinks to the published checkpoint, only `text_config.num_experts_per_tok`
changes (the `-k<n>` suffix names the arm). The same BF16 reference cache as the qwen4-mac KL files is used.

| model | arms |
|---|---|
| oQ4h-hc8 | k8 (base), k7, k6, k5 |
| oQ4e | k8 (base), k8 with the routed-decode patch off (`-nofuse`), k7, k6, k5 |
| oQ3.5h-hc8 | k8, the lower-bit control |

**Dynamic k (KL only).** A hook (`PYTHONPATH` sitecustomize, no change to the oMLX source) zeroes every pick whose
softmax weight is below a threshold tau, on oQ4h-hc8, tau in {0.004, 0.006, 0.010, 0.020}. The experts are still
gathered, so it saves no bytes and has no speed number: a data-dependent k needs variable shapes the kernels do
not have. It reports KL against the realized mean k per layer, as the upper bound on what a variable-shape kernel
could use. Its byte saving, k_mean/8 of the routed bytes read, is Derived arithmetic, not a measurement.

## Measurements

1. **Quality.** `tools.quant_kl score` on the 32,704 positions of the qwen4-mac corpus (code, prose, tool_json,
   wikitext), per arm: mean KL, p99, top-1 agreement vs BF16. Top-64 plus tail, so a lower bound on full KL
   (as in qwen4-mac). Prefill-shaped forward, so the fused decode plan does not enter this number.
2. **Speed.** Harness cells on the research server, one server start per arm: code prompts of 1K and 8K tokens,
   warm cache, c1, 256 output tokens, thinking off, MTP off and `mtp_fixed_depth: 1` (4 cells), 3 rounds, arm order
   rotated each round so every arm shares each stretch of time. Per cell: median `decode_tps` over rounds. MTP acceptance
   from the server log is recorded; an arm's MTP result is read with its acceptance, since a k-reduced drafter can
   change acceptance.
3. **Natural-text expert stats.** `tools/optkit/expert_stats.py` on the same oQ4e checkpoint with a natural mix: this
   repository's own Python source plus a public text dataset (wikitext) streamed at run time. Nothing is
   written to disk except counts. It checks whether the synthetic mix's dead-expert counts and coverage hold.

## The rule, fixed before the run

Speed point S = median decode tok/s of the cell; quality point Q = mean KL (all positions). The control is oQ3.5h-hc8 k8,
measured in the same session. "Match" means within 3% (the program's bar), speed relative, KL relative.

A k-reduced arm **counts** only if, against the control on the same model-independent axes, it either
- is faster than the control by more than 3% **and** has lower KL by more than 3%, or
- matches the control on one axis and is better by more than 3% on the other.

It counts for a given cell (1K or 8K, MTP off or on); a verdict says which cells. An arm that is slower than its own
k8 base is a failure of the idea regardless of KL. Dynamic-k arms are not scored by this rule: no speed number.

## Not established by this design

Task-level quality (GSM8K, tool use) is not measured: KL on 32,704 positions is a distribution distance, not an
accuracy. A single seed, one machine, one build. The result for k on oQ4e is mixed up with the fusion loss, which the
`-nofuse` arm separates but does not remove.

## Outcome (2026-12-06, run as predeclared except the dynamic-k threshold grid, see below; research build, one machine, 3 rounds, arm order rotated)

Data: `data/raw/topk-reduction/`, graded by `scripts/grade_topk.py`. KL is on the 32,704 qwen4-mac positions
(top-64 plus tail, a lower bound). The oQ4h-hc8 k8 arm reproduces the published KL (0.02820), so the config-copy
path is neutral at k=8 (Measured).

| arm | mean KL | top-1 | MTP off decode 1K / 8K (tok/s, median of 3) | vs its fair base |
|---|---|---|---|---|
| oQ4h-hc8 k8 | 0.0282 | 0.875 | 102.0 / 95.4 | base |
| oQ4h-hc8 k7 | 0.0447 | 0.861 | 102.2 / 95.5 | +0.2% / +0.1% |
| oQ4h-hc8 k6 | 0.0800 | 0.831 | 103.4 / 96.7 | +1.4% / +1.3% |
| oQ4h-hc8 k5 | 0.1433 | 0.791 | 103.6 / 97.2 | +1.6% / +1.8% |
| oQ4e k8 (stock, fused decode) | 0.0308 | 0.879 | 117.1 / 109.1 | |
| oQ4e k8, fused decode off | (same weights) | | 104.0 / 97.1 | base |
| oQ4e k7 / k6 / k5 | 0.0460 / 0.0808 / 0.1430 | 0.864 / 0.831 / 0.787 | 104.9 / 106.5 / 108.1 (1K); 97.8 / 99.3 / 100.8 (8K) | +0.8% / +2.3% / +3.9% (1K); +0.6% / +2.2% / +3.7% (8K) |
| oQ3.5h-hc8 k8 (control) | 0.0630 | 0.827 | 114.5 / 107.7 | +12.3% / +12.9% over oQ4h k8 |

Every oQ4e k<8 arm loses the fused decode path (`TOP_KS`): stock k8 is 12.6% faster than the same weights with it
off (Measured), a gap k reduction does not come near.

**Verdict (MTP off, the clean throughput cells): no k-reduced arm counts.** Dropping 3 of 8 experts (37.5% of the
routed reads) gains 1.6% to 1.8% on oQ4h-hc8 and 3.7% to 3.9% on oQ4e against its fair base, at 5.1x the KL,
while the control is 12% faster than oQ4h k8 at 2.2x its KL. Each k-reduced arm is 5.6% to 11.3% slower than the control.
(Measured; the 1.6%-3.9% gains are at or below the 3% bar for oQ4h and just above it for oQ4e k5.)

**The rule was met in four MTP-on cells and does not mean what it says.** oQ4h-hc8 k7 and oQ4e k7 pass in the
`mtp1` 1K and 8K cells, because they tie the control on speed with lower KL. The control itself is no faster than
oQ4h-hc8 k8 with MTP on (133.7 vs 133.4 tok/s at 1K), so k8 ties the same speed at KL 0.0282, below every k-reduced arm.
The rule compared to the control only; it should also have required beating the arm's own k8. Do not read these four
cells as a gain. MTP-on throughput also depends on the generated text through acceptance (outputs are not stored);
oQ4e k5 at 1K ran at 222 tok/s on 64 cycles for 256 tokens, which is not a speedup and the cause is not identified.

**Dynamic k (KL only, oQ4h-hc8). The tau grid changed after predeclaration.** The predeclared grid {0.004, 0.006, 0.010, 0.020} was
written for raw softmax weights (when `norm_topk_prob` was believed false). The hook was then corrected to threshold the
normalized combine weight, the one the block multiplies by, on which those values would drop almost nothing (the 8th
pick averages about 0.096), so the grid became {0.04, 0.06, 0.08, 0.10}. No dynamic-k score had been produced before the
change (the first hook run stopped at its normalization guard). Dropping picks whose combine weight is below tau (not renormalized): tau 0.04,
0.06, 0.08, 0.10 give mean k 7.99, 7.94, 7.56, 5.98 and KL 0.0284, 0.0300, 0.0400, 0.0740. Against the static arms:
mean k 7.56 at KL 0.040 (static k7: 0.0447, k8: 0.0282) and mean k 5.98 at 0.074 (static k6: 0.0800), so
a threshold keeps somewhat more quality per dropped pick than a fixed k. It has no speed number and the measured
static result says the dropped reads buy at most a few percent, so it is not a candidate.

**Natural text vs the synthetic mix** (`data/raw/expert-stats/oq4e-natural-seed0.jsonl`): synthetic text gives 296
dead experts summed over layers (median 6 per layer); natural text gives 52 (median 1), and 90% of the routed mass
needs a median of 127 experts against 78. The synthetic mix overstates concentration, and its dead experts are not
a pruning list (Observed, 53,342 natural tokens, one seed).

## Not established

Why decode barely moves with k (Inferred: at c1 on this build, routed-expert byte reads are not the limiting step,
consistent with `decode-path-map.md`; no trace here). Whether any of this holds on the production build's fused oQh
kernels. Task-level quality of any k-reduced arm. The MTP drafter also routes k experts in these arms, so MTP-on rows
are not a clean test of the main model's k.
