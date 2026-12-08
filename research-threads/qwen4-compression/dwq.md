# Does DWQ lower the KL of Qwen4-35B-A3B oQ4e at the same size?

**Status (2026-12-07): Closed 2026-12-06 as negative: Gate 1 failed (step-100 student 2.09 times the control's KL) and the run was stopped. Follow-up diagnosis and small runs are in [`dwq-diagnosis.md`](dwq-diagnosis.md), which also closed without a candidate.**

Written 2026-12-06, **before any training**. Follows [`dwq-feasibility.md`](dwq-feasibility.md), which showed that
training the expert scales and biases of layers 2 to 39 runs on this machine (114 modules, peak 39.46 GiB, 10 to
14 s per 512-token step) and that layers 0 and 1 cannot be trained (the kill follows backprop through layer 2's
PLE block). Survey item 6 in [`survey.md`](survey.md), question 2.

## Question

Distilled weight quantization tunes the quantization scales and biases of the already-quantized student so that
its output distribution moves toward the BF16 teacher's. Does a budget of about 3 hours of training lower the
mean top-64 KL against BF16, on text the training never saw, without hurting task scores or speed?

## Arms

| arm | what |
|---|---|
| **oQ4e** | the published-format student, unchanged (control) |
| **oQ4e+DWQ** | the same checkpoint with the scales and biases of the routed-expert `QuantizedSwitchLinear` modules of layers 2 to 39 replaced by trained values |

Same size by construction: only values inside existing tensors change. Every tensor keeps its name, shape and
dtype, and every other tensor is byte-identical. The checkpoint check (below) asserts it. Layers 0 and 1 expert
modules (6 of 120) stay at their oQ4e values, so this is a 114-of-120 DWQ, not a full one.

## Training setup (fixed now; one run, no tuning)

- **Trained:** `scales` and `biases` of the 114 expert modules in layers 2 to 39 (0.956B elements), held in
  float32 with Adam and cast to bfloat16 in the forward. Everything else frozen. Loading follows
  `scripts/dwq_probe.py`: mlx-vlm, fused HC and attention kernels switched off, gradient checkpointing.
- **Loss:** KL(teacher || student) on the teacher's top-64 ids plus one tail bucket, the same quantity
  `tools/quant_kl` scores (`kl.topk_kl`), computed in float32.
- **Optimizer:** Adam, learning rate 1e-5 with a 20-step linear warmup and cosine decay to 10%, batch 1 sequence
  of 512 tokens, one pass over the training cache in a fixed shuffled order. The rate is a first choice, not a tuned one.
- **Budget:** 861 steps over 861 sequences of 512 tokens (0.44M tokens), about 3 hours at the measured step time.
  900 sequences were built; 39 (38 code, 1 tool_json) share a 32-token window with a held-out sequence, because the
  synthetic templates repeat short spans across seeds, and were dropped before any training (amended 2026-12-06,
  before the first step).
  One run. A negative result here does not say anything about other rates, longer runs or the 6 frozen modules.
- **Teacher targets:** the BF16 checkpoint through `quant_kl reference`, k=64.

### Training corpus, kept apart from the evaluation set

The evaluation set is the existing cache `qwen4-35b-a3b-bf16-r849378c` (64 sequences of 512 tokens, seed 0:
synthetic code, tool JSON and prose, plus the wikitext-2 **test** split). It is never trained on.

The training corpus uses the same four categories (225 sequences each), with two differences, each for a reason:

- **Synthetic categories use seed 1.** The generators are seeded templates, so a different seed gives different
  sequences, not a different distribution. **Consequence:** the synthetic categories of the held-out set are
  in-distribution for the training set, and a KL gain there overstates what DWQ would do on real text. The
  wikitext category is the check that does not share generators.
- **The wikitext category reads the wikitext-2 train split**, fetched at run time and never written to disk.
  Train and test splits are disjoint articles.

`quant_kl reference` gets two options, `--wiki-split` and `--wiki-pages`, whose defaults reproduce the existing
cache. The cache stores token ids and numbers only. The build asserts that no 32-token window of any training
sequence appears in any evaluation sequence, and that no training sequence equals an evaluation sequence.

## Measurements

All on the 32,704 held-out positions unless stated, and matched in time where a pair is compared.

1. **KL.** `tools.quant_kl score` of both arms against the held-out cache, in one session. Mean KL, p99, top-1
   agreement, per category.
2. **Task quality.** The PLE and GDN gates' evals ([`ple-precision.md`](ple-precision.md) "Task quality",
   [`gdn-uniform.md`](gdn-uniform.md) gates C and D): `evals.run --tasks tools,gsm8k --n 200`, `--tasks vision
   --n 60`, and `--tasks tools_long --n 25 --needle-lengths 32768`, seed 0, greedy, thinking off, both arms in one
   server session, the control arm first for each task.
3. **Speed.** `tools.optkit.compare`, control against DWQ, three rounds with the arm order rotating, 1,024-token
   prompts, 256 output tokens, MTP depth 0 and 1. Decode speed is unchanged by construction (same format, same
   shapes, same kernels), so this is a check that nothing was broken, not a test of a speed claim.
4. **Size.** Stored bytes of both directories, and a per-tensor dtype and shape comparison.

## Gates (graded on the numbers, none changed after they are read)

- **Gate 1, KL.** Held-out mean KL of oQ4e+DWQ is at most 0.95 times the control's **and** at least 0.001 lower in
  absolute terms (the earlier table study moved 0.0009 between two nominally equivalent builds, and the tool
  reports no interval), **and** the wikitext category's mean KL is not above the control's.
- **Gate 2, task quality.** Fail if, on any of tools, gsm8k or vision, oQ4e+DWQ's Wilson 95% upper bound is below
  the control's score. For tools_long: score at least the control's minus 0.05 and the share of turns with no
  parsable call at most the control's plus 0.03; if the control scores under 0.70 the gate is uninformative, not
  passed. Differences under about 5 points on n=200 and 15 on vision n=60 cannot be resolved.
- **Gate 3, speed.** In every cell: median decode tok/s at least 0.95 of the control's, median TTFT at most 1.05
  of its, and median MTP accept rate within 0.05 of its.
- **Gate 4, size.** Stored bytes equal, every tensor's dtype and shape equal.

**Positive** if all four pass. **Negative** if Gate 1 fails; Gates 2 to 4 are then still run if cheap and
reported. A pass on Gate 1 with a failure of Gate 2 or 3 is reported as a quality trade, not a positive.
A pass says what this one run did on this corpus; it does not say DWQ generalizes to other text.

This run publishes nothing. If all four gates pass, a release follows the separate release-gate process, as with ple2.

## Result

Recorded 2026-12-06. **This is a deviation from the predeclared budget.** The 861-step run was stopped by decision
after step 130 because the training loss was rising, and Gate 1 was graded on the checkpoint written after step 100
(the last one saved), not on a finished run. Gates 2 to 4 were not run: Gate 1 failed, and the student was exported only to a staging
directory for scoring, not to a served one. Rows: [`data/raw/dwq/train-log-oq4e-r1.jsonl`](data/raw/dwq/train-log-oq4e-r1.jsonl),
[`data/raw/dwq/kl-heldout-step100.jsonl`](data/raw/dwq/kl-heldout-step100.jsonl).

### Training loss rose (Observed)

Each training sequence was seen once, so every logged loss is the loss on a sequence the student had not trained on
yet. Mean loss in bins of 32 steps (bin sizes 1 to 13 sequences, so each mean is noisy):

| category | steps 0-31 | 32-63 | 64-95 | 96-127 |
|---|---:|---:|---:|---:|
| code | 0.0155 | 0.0273 | 0.0223 | 0.0260 |
| prose | 0.0505 | 0.0624 | 0.0906 | 0.0853 |
| tool_json | 0.0199 | 0.0493 | 0.0315 | 0.0318 |
| wikitext | 0.0727 | 0.0940 | 0.1172 | 0.1154 |

The loss is higher than in the first bin in all four categories. The learning rate was at its 1e-5 peak from step 19.
Step 0 was the unmodified student, so the first bin is close to the control.

### Gate 1, held-out KL (Measured, one session, control first)

| arm | mean KL | p99 KL | top-1 | code | prose | tool_json | wikitext |
|---|---:|---:|---:|---:|---:|---:|---:|
| oQ4e (control) | 0.03075 | 0.3693 | 0.8785 | 0.00704 | 0.02274 | 0.01547 | 0.07777 |
| oQ4e + DWQ, step 100 | 0.06437 | 0.6984 | 0.8223 | 0.02986 | 0.07151 | 0.02869 | 0.12742 |

- **Gate 1 fails.** The requirement was a mean KL at most 0.95 times the control's. The step-100 student's mean KL is
  2.09 times the control's, and it is worse in every category, including the wikitext category the gate also checked.
  Top-1 agreement fell from 0.8785 to 0.8223.
- **Not established:** why training hurt. The learning rate, the 1e-5 step size relative to the scales' bf16 spacing,
  batch size 1, and a mismatch between the plain-MLX forward trained through and the fused forward `quant_kl score`
  runs were all candidate causes; no control here separated them. The in-graph loss matched `kl.topk_kl` on the same
  logits at step 0 (0.006438 against 0.006438), so the loss itself was computed as intended.
- **Not established:** that DWQ cannot lower KL on this model. One run, one learning rate, a checkpoint at step 100
  of a schedule that decays to step 861, 114 of 120 modules. The result is that this configuration made the student
  worse, not that the method fails.
- Gates 2 to 4 are ungraded.

### Pace, observed context (cause not established)

Steps 1 and 2 took about 16 and 18 s; later steps took 30 to 90 s (median 60 s from step 11), against 10 to 14 s in
[`dwq-feasibility.md`](dwq-feasibility.md). During the run swap was about 34.0 to 34.6 GB of 34.8 to 35.8 GB used
and the compressor held about 32 GB, with other resident jobs on the machine. Peak MLX memory was 38.94 GiB throughout.
The cause was not isolated. One untested possibility is page-cache eviction of the memory-mapped weights on the
external disk under memory pressure.
