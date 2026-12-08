# Can merging similar routed experts of oQ4e beat the lower-bit oQ3.5h-hc8 at the same size?

**Status (2026-12-07): Closed 2026-12-06: the stage B gate failed in every layer, no merged arm was built. Merging is not retried here; routing-weighted distance and trained merges are not tested.**

Written 2026-12-05. Stage A (weight and co-activation similarity of the BF16 reference) had been run before this
file was written and is reported as a result below; stages B and C had not been run.

## Question

The survey (`survey.md`, item on merging) rates merging below pruning: REAP's Table 2 puts HC-SMoE and M-SMoE well
under REAP on generation at 50%, and a merged expert must be re-quantized. The question is still open for one
size point: drop 48 of 256 routed experts per layer by merging (not pruning) and compare against the published
lower-bit build of the same size.

## Sizes (Derived from `tools/optkit/adapter.py`, stored bytes)

oQ4e: 35.215 GB total, 18.119 GB routed experts (452,984,832 bytes per layer, uniform). Control oQ3.5h-hc8: 31.819 GB.
Removing 48 of 256 experts per layer takes 18.119 x 48/256 = 3.397 GB: 31.818 GB total (router rows, 0.04 GB, not
counted), within 0.001 GB of the control. The arm is **M208**: 208 clusters per layer.

## Stage A result: weight space and co-activation (Observed; data `data/raw/expert-merging/similarity-bf16-natural.jsonl`)

`tools/optkit/expert_similarity.py` on the BF16 reference, all 40 layers, gate/up/down flattened per expert:

- No two experts are alike in weight space. The largest cosine between any two experts in any layer is 0.012 (0.0059
  with the layer's mean expert removed); no pair anywhere exceeds 0.3. Each expert's nearest partner sits at relative
  distance 1.409 to 1.413 (orthogonal vectors give 1.414).
- After the best permutation of the 512 intermediate neurons (Hungarian match on 12 co-activated and 12 random pairs in
  layers 0, 10, 20, 30, 39), the pair cosine is at most 0.112; random pairs average 0.04 to 0.045, the most co-activated
  pairs 0.05 to 0.08. That is the level the matching reaches between unrelated vectors, so alignment finds no hidden
  shared structure either (the match is over 512 neurons, so a positive floor is expected).
- Co-selection is not flat: the median expert's best co-selection partner has cosine 0.19 to 0.36, and the largest is
  0.94. Weight cosine and co-selection cosine correlate 0.03 to 0.22 per layer.

So the weight-space premise of merging by averaging (experts near each other, or alignable) is not supported for
this model. That does not decide the question: orthogonal weights can compute similar functions.

## Stage B: functional similarity, then the gate (GPU, oQ4e; predeclared here)

Run oQ4e on 4,096 natural-corpus tokens (the expert-stats natural mix, 2 sequences, seed 0). For each layer, apply
**every** expert to every token (dense) and form the output distance
D_ij = mean_t ||o_i(x_t) - o_j(x_t)||^2 / ((mean_t ||o_i||^2 + mean_t ||o_j||^2) / 2),
reported as sqrt(D): 0 identical, 1.414 uncorrelated at equal norm. Dense over all tokens, not weighted by routing, so it is
the HC-SMoE-style output similarity; whether it predicts the loss on routed tokens only is Not established.

**Gate.** Stage C is built only if, in at least 30 of 40 layers, the median over experts of the best-partner sqrt(D) is
at most 0.5. If not, no merged arm is built and the outcome is "no functional basis for merging at 48 per layer", with
stage A and B as the evidence.

## Stage C: the merged arm (only if the gate passes)

- **Clustering.** Per layer, average-linkage agglomerative clustering on sqrt(D) from 256 to 208 clusters.
- **Merge.** A cluster's weights are the frequency-weighted mean of its members' dequantized tensors (frequency =
  the natural-text selection counts of `expert-stats/oq4e-natural-seed0.jsonl`), re-quantized with `mx.quantize` at the
  tensors' own bits and group size. The router row of a cluster is the same weighted mean of its members' rows, and
  the router has 208 outputs. Tokens still pick 8 clusters. Shared expert and everything outside routed experts are
  copied unchanged. The MTP head keeps 256 experts and cannot be served in a 208-expert config, so MTP is off.
- **Control.** oQ3.5h-hc8, the recorded `kl-oq3.5h-hc8.jsonl` (mean KL 0.0630, top-1 0.827) for quality; a fresh
  pair matched in time for decode.
- **Measurements.** `tools.quant_kl score` on the 32,704 positions; size from adapter bytes; decode with
  `tools/optkit/compare.py`, 1K and 8K code prompts, 256 tokens, MTP off, 3 rounds, order rotated, arm against control.
- **Rule, fixed now.** M208 counts only if its measured size is within 0.5% of the control or smaller, its mean KL is
  lower than the control's by more than 3%, and its decode is not more than 3% slower. Anything else is a no.
  Because tokens still read 8 experts, no decode gain over oQ4e is expected; this is a size and quality test.

## Not established by this design

Task-level quality (tool JSON validity, GSM8K): the survey notes that merging loses on generation while looking fine
on perplexity, and a KL pass would not show that; a pass here would need those graded before any claim. Whether the
stage B distance predicts which merges are harmless. One seed, one calibration mix, one build, oQ4e as the merge base
and not the production oQ4h-hc8.

## Stage B outcome (2026-12-06): the gate fails; no merged arm was built

`tools/optkit/expert_function.py` on oQ4e, the natural mix (this repository's source plus streamed wikitext, seed 0),
all 40 layers; data `data/raw/expert-merging/function-oq4e-natural.jsonl`. The run used 8,192 tokens in 4 sequences, not
the 4,096 written above (the corpus builder rounds the sequence count up); the gate does not depend on the count.

- The median over experts of the best-partner output distance is between 1.365 and 1.409 in every layer (1.414 is
  uncorrelated at equal norm). The gate asked for at most 0.5 in at least 30 of 40 layers: it holds in none (Observed).
- No expert in any layer has a partner within 1.0: the closest pair anywhere is at 1.064. Experts under 0.5, 0.8 and
  1.0: 0, 0 and 0 of 10,240 (Observed).
- So the two predeclared checks agree: the experts are neither close in weight space (stage A) nor in what they compute on
  these tokens (stage B). Averaging two of them keeps no more than a fraction of either's function. Stage C was not
  built, and the size-matched comparison with oQ3.5h-hc8 was not run.

Not established by this: dense output distance weights every token equally, while a merge only has to hold on the tokens
routed to the pair; a routing-weighted distance was not computed. Expert merging with a retrained or distilled merged
expert, as in the papers that recover quality by training, is out of scope for a no-training build and is not tested.
