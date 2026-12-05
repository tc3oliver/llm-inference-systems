# Does REAP expert pruning of oQ4h-hc8 beat the lower-bit oQ3.5h-hc8 at equal or smaller size?

Written 2026-12-05, before any saliency was computed or any pruned arm was built. Nothing here was run except
the size arithmetic from the checkpoint headers and the aggregation tests.

## Question

The survey (item 3) reads REAP's own Table A5 as saying quantization beats expert pruning at 4 bits and above, with no
point at 4-bit plus pruning against 3-bit unpruned. This is that point for Qwen4-35B-A3B. Drop the lowest-saliency
routed experts of oQ4h-hc8, keep every Super Expert, and compare with the published lower-bit build oQ3.5h-hc8.

## Sizes (Derived from `tools/optkit/adapter.py`, stored bytes)

| build | routed experts GB | total GB |
|---|---|---|
| oQ4h-hc8 | 18.086 | 35.182 |
| oQ3.5h-hc8 (control) | 15.431 | 31.819 |

oQ3.5h-hc8 also lowers the gdn and attention bits, so its total is 3.36 GB under oQ4h-hc8 while its routed experts are
2.66 GB under. Pruning a fraction f of routed experts removes 18.086 f GB (the router rows are 0.042 GB in all and are
not counted; a pruned router loses the same fraction of its rows).

| arm | experts kept per layer | total GB (Derived) |
|---|---|---|
| P25: prune 64 of 256 | 192 | 30.66 |
| P19: prune 48 of 256, the total-size match to the control | 208 | 31.79 |

P25 is the question as asked (25%); P19 is the arm whose total matches the control to within 0.03 GB, so it is the
fairer size comparison. "Equal routed-expert bytes" would be 38 pruned, but the control spends its other savings
elsewhere, so total stored size is the axis used.

## Method

1. **Scoring** (`tools/optkit/expert_saliency.py run`). Forward the calibration mix through oQ4e-mtp, the checkpoint
   the earlier expert-stats run used. Per layer and expert, REAP saliency = the mean over the calibration tokens that
   route to the expert of router_weight times the L2 norm of that expert's output. The router weight is the
   renormalized top-8 the block combines with (`norm_topk_prob` defaults to true for this architecture and the
   checkpoint omits it; corrected before any run, the first draft read it as false). The BF16 model (113.65 GB) is
   not used: the quantized model fits, so no layer streaming is needed. The scores come from oQ4e and are applied to
   oQ4h-hc8; the two are quantizations of the same source with the same expert order, so the indices line up, and
   that the saliency order transfers is **Inferred**, not checked. An expert never routed to scores 0 and is pruned first.
2. **Calibration.** The natural mix (this repository's Python source plus streamed wikitext), seed 0, 2,048-token
   sequences, about 64K tokens; same per-layer router and `switch_mlp` hooks as `expert_stats.py`. The KL corpus also
   draws on wikitext, code, prose and tool JSON, so calibration and scoring overlap in domain. Whether any paragraph
   is shared is not checked; the wikitext KL category is read with that caveat.
3. **Super Experts scan.** From the same pass, the largest absolute value of each expert's output over the tokens
   that reached it (a_{l,e}). An expert is super when a_{l,e} exceeds the 99.5th percentile of a over all
   (layer, expert) pairs and exceeds a tenth of the global maximum (Su et al., 2507.23279, Eq. 6, read 2026-12-05).
   Super experts are never pruned. The paper also restricts to layers where a massive-activation pattern is
   detected; that detection was not specified in the text read, so the restriction is not applied, which can only
   protect more experts. Correction made before any run: the first draft of this file used the 99th percentile and
   marked the rule UNVERIFIED; the 99.5th is the paper's.
4. **Plan** (`expert_saliency.py plan`): per layer, the n lowest-saliency unprotected experts, ties to the lower index.
5. **Build** (`tools/optkit/prune_experts.py`, from oQ4h-hc8). Slices every leading-expert-axis tensor under
   `mlp.switch_mlp.` and the router rows to the kept indices, keeping the original order, and sets `num_experts`;
   Hadamard sign tensors are not expert-indexed and are kept. The MTP head is copied unpruned (no saliency was scored
   for it), so the pruned arms cannot serve MTP and the size table counts the MTP head unpruned; decode is read MTP
   off. A build that fails to load, or whose first generation is not finite, is a failed arm, reported as such.

## Measurements

- **Quality.** `tools/quant_kl score` on the 32,704 positions of the qwen4-mac corpus, mean KL, p99, top-1 vs BF16, per
  category. Top-64 plus tail, so a lower bound on full KL. The control row is the recorded `kl-oq3.5h-hc8.jsonl`
  (same positions, same reference).
- **Size.** Adapter stored bytes of the built arm; the Derived table above is replaced by the measurement.
- **Decode.** Only if an arm passes the rule: the compare runner, the arm against the control, alternated in time
  (a pair matched in time), 1K and 8K code prompts, 256 output tokens, MTP off, 3 rounds. Fewer experts do not
  change the 8 read per token, so no decode gain is expected from pruning; a difference would come from memory
  residency and cache behaviour, and is read as such (Inferred).

## The rule, fixed before the run

Mean KL of the arm vs mean KL of oQ3.5h-hc8, at an arm total size at or below the control's 31.82 GB.

- **Pruning wins** if mean KL is lower than the control's by more than 0.001 (the earlier table study moved 0.0009
  between two nominally equivalent builds, so smaller differences are not read) **and** neither the `tool_json`
  category mean KL nor the p99 is worse than the control's. If mean KL wins but either of those is worse, the verdict
  is **mixed**, and which one is stated.
- **Pruning loses** if mean KL is higher than the control's, or within 0.001 of it. P25 and P19 are graded
  separately and a verdict names the arm. Passing P25 and failing P19 would be read as a size effect, not a win.
- A saliency plan whose Super Experts scan flags nothing is reported as such; the scan then gates nothing.
- The expected result, from REAP's Table A5, is that pruning loses. A pruning win would be the surprise.

## Not established by this design

Task quality (tool-call validity, runaway rate, GSM8K) is not measured: KL on 32,704 positions is a distribution
distance, and the pruning literature reports hard failures that KL can understate (2611.12240). A pass here is a
reason to run the task suite, not a result. One seed and one calibration mix. The 32 GB-cap load check is a separate
question. Saliency from oQ4e transferring to oQ4h-hc8 is Inferred.
