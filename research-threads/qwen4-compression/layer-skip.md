# Can skipping the least sensitive decoder layers of oQ4h-hc8 beat the lower-bit oQ3.5h-hc8 on speed and KL together?

**Status (2026-12-07): Closed 2026-12-06: stopped by the predeclared rule on KL (skipping 6 layers gives 0.246 against 0.0282); no speed run.**

Written 2026-12-06, before any layer was scored. Nothing here was run except the unit tests.

## Question

If some decoder layers barely change the output, skipping them removes their decode cost entirely: a skipped layer reads no
weights. The `topk-reduction.md` result (routed-expert reads are not what limits c1 decode on this build) says
fine-grained savings inside a layer pay little; removing whole layers is a different lever. Is there a set of layers whose
removal costs less KL than the pure-quantization control oQ3.5h-hc8 while decoding faster than it?

## Definitions

- **Whole-layer skip (`layer`).** The layer returns its input hidden state: its attention or GDN branch, its MoE block and its
  hyper-connection update are all bypassed. For a gated-delta-net layer the recurrent state is simply never updated
  and nothing downstream reads it. In the KL scoring there is no cache, so this is exact for that pass; in serving
  it also means the layer's cache entries stay empty.
- **MoE-only skip (`moe`).** The MoE block's output is replaced by zeros; attention or GDN and the hyper-connections run
  as before.
- KL is the mean KL against the BF16 reference on the 32,704 qwen4-mac positions, the same instrument as every published
  arm (top-64 plus tail, a lower bound). The unmodified model is scored first in the same process as the `base` row and
  must reproduce the recorded oQ4h-hc8 value; a layer's sensitivity is its KL minus that row.

## Stage 1: sensitivity table (smoke, then full)

`tools/optkit/layer_sensitivity.py score` on oQ4h-hc8: the `base` row, then for each of the 40 layers the `layer` and `moe`
variants. Smoke: every 8th sequence of the corpus (8 of 64, two per category, 4,096 positions) to rank layers.
Full: all 64 sequences for both variants, the numbers that are quoted. The smoke ranking is exploratory and is used
to choose the layers of the arm; the arm's quality is then scored on the full corpus.

## Stage 2: the arm, predeclared now

- **How many layers.** Skipping N of 40 layers can speed decode by at most 40/(40-N)-1 if the layers were the whole step
  (N=5: 14.3%, N=4: 11.1%). The control is faster than oQ4h-hc8 by 12.3% to 12.9% at MTP off in the same-session data
  (`data/raw/topk-reduction/speed-*.jsonl`, 1K and 8K), so N=4 cannot reach it even at best. The layers are less than the
  whole step (the lm_head, PLE gather and embeddings stay), so the arms are **N = 6, 8 and 10**, nested: skip the N least
  sensitive layers by the smoke `layer` ranking.
- **Excluded layers.** Layers 0 and 3 are never skipped in a served arm: the model reads the cache offset and masks from
  the first GDN layer (`ssm_idx`) and the first full-attention layer (`fa_idx`), and a skipped layer's cache is never
  advanced (read from `qwen4_exp/language.py`, Inferred to break decode). They are still scored in the table.
- **Serving the arm.** A `PYTHONPATH` hook that makes the chosen layers return their input, no change to the oMLX source,
  as with the earlier hooks; it prints one line per skipped layer so the first output shows it engaged. If the decode
  path does not call the layer module (a fused whole-model step), the arm fails to engage and is reported as failed, not
  as a speed result.
- **Quality.** `layer_sensitivity.py arm` scores the nested sets on the full corpus (mean KL, p99, top-1).
- **Speed.** Harness cells as in `topk-reduction.md`: code prompts of 1K and 8K tokens, warm cache, c1, 256 output tokens,
  thinking off, MTP off, 3 rounds, arm order rotated, one server start per arm; arms: oQ4h-hc8, the three skip arms,
  oQ3.5h-hc8. MTP-on is not measured: the MTP head reads the full model's final state, so a skipped trunk changes
  its input and acceptance in a way this test does not isolate.

## The rule, fixed before the run

Control: oQ3.5h-hc8 in the same session (decode) and its recorded KL (0.0630, `qwen4-mac/data/quality/kl-oq3.5h-hc8.jsonl`).
"Match" means within 3%. A skip arm **counts** only if, on both context lengths, it either
- is faster than the control by more than 3% and has lower KL by more than 3%, or
- matches the control on one axis and is better by more than 3% on the other,

and is also faster than oQ4h-hc8 unmodified (a lesson of the top-k test: tying the control is not enough if the base ties
it too). A KL below the control's alone does not count; it must be paired with the speed.

## Not established by this design

Task-level quality (a layer-skipped model may fail on long generation or tool JSON while its text KL looks fine, the
pattern the survey reports for pruning). Whether sensitivity measured on 512-token text holds at long context. MTP.
One seed, one build, one checkpoint; the table also does not say whether two individually cheap layers are cheap together,
which is why the arms are scored as sets.

## Amendment 2026-12-06, after the smoke run and before any arm was scored

Smoke (`data/raw/layer-sensitivity/smoke-oq4h.jsonl`, 81 rows, every 8th sequence, 4,088 positions): the unmodified model
scores 0.0290 on this subset. Skipping layer 0 alone gives KL 12.0, and the least sensitive single layer, 28, adds
0.030 (Observed). That one layer already costs about as much as the whole gap between the base and the control oQ3.5h-hc8
(+0.035 on the full corpus).

Layers chosen by the smoke `layer` ranking, layers 0 and 3 excluded, as the section above fixed:

| arm | layers skipped |
|---|---|
| S6 | 12, 13, 21, 28, 30, 34 |
| S8 | 8, 12, 13, 21, 26, 28, 30, 34 |
| S10 | 8, 9, 12, 13, 16, 21, 26, 28, 30, 34 |

Summing the single-layer deltas predicts a KL of about 0.22 for S6, against the control's 0.063 (Inferred: additivity is not
measured, which is what the scoring of the three sets tests). The sets are scored on the full corpus. Because the rule needs both axes,
**if every set has a mean KL above the control's, no speed run is made**: the arm cannot count, and a served-layer-skip
hook would be built for nothing. If any set has lower KL than the control, the speed pair is run as predeclared. The full
sensitivity table (all 64 sequences, both variants) is scored in the same job for the record and as the options table's input.

## Outcome 2026-12-06: stopped by the rule, no speed run

Full corpus, 32,704 positions (`data/raw/layer-sensitivity/arms-oq4h.jsonl`, Observed). The base row reproduces 0.0282.

| arm | layers skipped | mean KL | p99 | top-1 |
|---|---|---:|---:|---:|
| base (oQ4h-hc8) | none | 0.0282 | 0.37 | 0.875 |
| S6 | 6 | 0.246 | 2.88 | 0.721 |
| S8 | 8 | 0.307 | 3.58 | 0.710 |
| S10 | 10 | 0.414 | 4.11 | 0.671 |
| control oQ3.5h-hc8 (recorded) | | 0.0630 | | |

Every set has a mean KL above the control's: S6 is about 3.9 times the control and 8.7 times the base. The amendment's
stop rule therefore applies, and no served-layer-skip hook was built and no speed pair was run. The arm cannot count,
whatever its speed (Derived from the predeclared rule).

Additivity check (Derived from the full table, `full-oq4h.jsonl`): summing the single-layer `layer` deltas over each set
gives +0.214 (S6), +0.293 (S8) and +0.369 (S10); the measured deltas over base are +0.218, +0.279 and +0.386. Single-layer
deltas predicted the sets to within about 6% here, so for this build the table is a usable predictor of the cost of a skip
set (Derived from measured KL, over three sets; one checkpoint). The least sensitive single layer in the full table, 28, adds +0.033, about as much
as the whole base-to-control gap (+0.035).

Not established: that no useful layer skip exists. This tested whole-layer removal without any repair; a skipped layer
with a learned correction, or skipping only the MoE block (the `moe` rows are cheaper, least +0.019 for layer 9, but
still more than half the gap for a single block), was not tried as an arm. Task-level quality and MTP were not measured.
