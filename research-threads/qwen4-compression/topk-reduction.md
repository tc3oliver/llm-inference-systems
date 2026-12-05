# Does routing fewer experts per token buy decode speed at a lower KL cost than a lower-bit checkpoint?

Written 2026-12-05, before any k-reduced arm was run. Nothing here was run except the source read.

## Question

`data/raw/expert-stats/oq4e-seed0.jsonl` (Observed): the router has 256 experts and picks 8 per token, with
`norm_topk_prob` false. The 8th pick carries about 9.5% of the top-8 weight (absolute weight about 0.008).
Routed experts are 51% of stored bytes and decode reads 8 of them per layer per token, so fewer picks could cut
decode bytes. Does a k-reduced arm of oQ4h-hc8 or oQ4e (k = 7, 6, 5) beat moving to a lower-bit pure quantization,
oQ3.5h-hc8, on speed and KL together?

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
