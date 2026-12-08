# Does calibrating oQ with image+text inputs change which layers get bits, or vision quality?

**Status (2026-12-07): Parked 2026-12-07 (see 'Parked' below): the POC proceeded by the letter of its rule (rho 0.86 to 0.87), but the vision eval here cannot resolve the effect and the seed-fixed text rerun is not queued. Nothing running.**

Written 2026-12-07, before any run. Step 1 (reading the quantizer) is done; nothing has been run on the GPU and no image has
been fetched. Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).

## How oQ calibration works (read from the research oMLX fork; Observed in code, not exercised)

Paths are relative to the `omlx` fork's `omlx/oq.py` unless stated.

- **Two statistics, both from the same text boundary.** (a) The per-layer sensitivity: `_streamed_sensitivity_layer`
  (`:11171`) runs one block in float, temporarily quantize-dequantizes its weights, runs it again, and scores the
  relative MSE of the two outputs; the float output feeds the next layer. (b) The imatrix: per-input-channel activation
  statistics for every linear and every expert (`_collect_imatrix_from_model`, `:10317`), used to weight the rounding
  refinement (`_refine_affine_codes`, `:7185`) and expert importance. Both start from token embeddings only.
- **Data.** `_load_calibration_data` (`:8658`) returns an array of token ids: the built-in corpora in
  `oq_calibration_data.json` / `oqe_calibration_data.json` (code, English, Korean, Chinese, Japanese, tool calling, chat,
  reasoning) or a Hub text dataset. The sensitivity boundary is its own draw (`_streamed_sensitivity_state`, `:11078`;
  defaults 128 samples of 256 tokens, `:8600`); the production oQe imatrix used corpus `oqe_code_multilingual`, 128 to
  1,024 samples of 512 tokens.
- **No image path exists.** `_streamed_embed` embeds token ids, and the Qwen4 state (`_streamed_qwen4_exp_state`, `:10969`)
  tiles that embedding over the four hyper-connection streams with sequential position ids. Nothing feeds vision-tower
  output into the boundary.
- **The vision tower is never quantized.** `_is_vision_tensor` (`:1032`) keeps it in full precision. Image-aware calibration
  can therefore only move **language-model** decisions: the layer sensitivity scores and the imatrix.
- **How the sensitivity map is used.** `_build_quant_plan` (`:1452`, map read at `:1382` and `:1528`) turns each layer's score
  into a boost tier through `_sensitivity_tier` (`:1339`): ratio to the largest score of at least 0.5 gives +4 bits, at least
  0.2 gives +2, otherwise +1, applied to the non-expert tensors of that layer under a byte budget. The decision is a
  threshold on a ratio, so a layer sitting near 0.2 of the maximum flips tier on small score changes.
- **Baseline available without a run.** The shipped oQ4e/oQ4h build recorded its 40 text-only layer scores in its imatrix report
  (Observed; maximum at layer 23, 0.0737; layers 22 and 23 are above ratio 0.5; layers 0, 13, 14, 18, 29, 33, 36 and 39 are within
  30% of the 0.2 ratio line, 0.0147). It is the check that this study's own text-only arm reproduces the production statistic.

## Question

Does adding image tokens to the calibration boundary change (1) the per-layer sensitivity ranking, (2) the bits the allocator
assigns, or (3) vision quality of a build re-allocated with it?

## POC (cheap; 1 and 2 only)

BF16 source (the quantized oQ4e cannot be used: quantize-dequantize of already-quantized weights at the same width perturbs
almost nothing, so its sensitivity is not the production statistic). One streamed pass over the 40 blocks; each block is
loaded once and scored against every arm's state, so the arms share the machine and the weights read.

- **Arm T (text only).** 32 sequences of 512 tokens from the production sensitivity corpus, three seeds (T0, T1, T2).
- **Arm M (mixed).** 32 sequences of 512 tokens, each one chat-templated user turn holding one 448 x 448 image (196 image
  tokens by the processor's rule, about 38% of the positions) followed by text drawn from the same corpus; three seeds
  (M0, M1, M2). Image embeddings are the BF16 vision tower and merger output, merged into the token embeddings by the model's own
  input-embedding path. Position ids are sequential, as in `_streamed_qwen4_exp_state`, not the 3-axis grid a served image uses
  (a stated approximation).
- **Images.** The vision eval's own synthetic renders (`evals/tasks.py`, `vision_case`: shapes to count, digits to read, a colour),
  resized to 448 x 448, so no third-party image or licence question arises and nothing is fetched. **Limitation (decided
  2026-12-07):** these images are simple, high-contrast and low in texture. A result here says nothing about the activations
  that photographs or documents produce; a kill on synthetic renders does not kill image calibration on real images.
- **Statistic.** The relative MSE per layer exactly as `_streamed_sensitivity_layer` computes it, oQ level 4. Secondary, in arm M
  only: the same MSE restricted to image-token positions and to text-token positions.
- **Plan diff.** `_build_quant_plan` run on the BF16 tensor shapes with each arm's map (CPU, no weights), compared tensor by tensor.
  Validity first: the plan from the recorded production map must reproduce the shipped checkpoint's non-expert bit assignment.

### Validity (a run that fails these answers nothing)

1. Arm T reproduces the recorded production map: Spearman rho >= 0.9 against it. If not, the pipeline here is not the production
   statistic and no verdict is drawn.
2. The noise floor: rho between T0 and T1 and between M0 and M1. If the within-arm rho is below 0.9, the criterion below cannot be
   read at this sample size and the outcome is "no answer".
3. Image tokens were present: the M arm's boundary has 196 non-text positions per sequence.

### Kill rule, fixed before the run

Let rho_TM be the Spearman correlation of the 40-layer ranking, mean over the 3 x 3 cross pairs of T and M seeds, and let the plan
difference be the number of tensors whose assigned bits differ.

- **Kill (image-aware calibration does not change the decisions):** rho_TM >= 0.9 **and** the T-versus-M plan difference is no larger
  than the T-versus-T plan difference (the seed noise; an allocator that flips layers between two text draws is not evidence for
  images). No vision eval is run.
- **Proceed:** rho_TM < 0.9, or the T-versus-M plan difference exceeds the T-versus-T one, with validity met. Then a vision eval is
  predeclared in this file before any build: `--tasks vision --n 60` of a re-allocated build against the current one at the same size
  (within 1% of bytes). At n = 60 the 95% interval is about +-11 points, so that eval can only catch a large change; it is a screen,
  and an image-prompt KL against BF16 would be the sharper test (it needs a BF16 streamed reference on image prompts, hours).
- **Prediction (so it can be wrong):** rho_TM about 0.9 to 0.95 (the sensitive layers are driven by weight outliers that do not depend on
  modality), and some tier flips near the 0.2 line in both comparisons. I expect the kill to hold or the result to be "no answer"
  because of the noise floor. A clear change would be layers where the image-only MSE is much larger than the text-only MSE.

## Built before any GPU run (2026-12-07)

- [`scripts/image_calib_sens.py`](scripts/image_calib_sens.py): the streamed driver. Boundary: `<vision_start>`, 196 image tokens
  (vision tower and merger output of the BF16 source), `<vision_end>`, then corpus text, untemplated like the quantizer's own text
  boundary. Per block it scores all arms from one weight load: float forwards for every arm, one temporary quantize-dequantize,
  quantized forwards, restore. Boundary construction was run on CPU (196 image positions per M sequence); the block forward needs the GPU
  (the CPU `gather_mm` supports float32 only), so it is untested until the first GPU step, which is a 2-layer, 2-sequence smoke.
- [`scripts/image_calib_grade.py`](scripts/image_calib_grade.py): the validity checks, Spearman, plan diff and the verdict rule, CPU only.
- **Plan stage validity, Observed (CPU, no weights):** `_build_quant_plan` at level 4 on the shapes recovered from the shipped oQ4e
  headers, fed the recorded production sensitivity map, reproduces the shipped bit width of all 748 quantized tensors (0 differences).
  The grader was also exercised on synthetic score vectors (a mechanical test, no result).
- Not matched to the production corpus: production scored 128 samples of 256 tokens; this POC uses 32 of 512 so that one
  image is 38% of a sequence rather than 77%. The text-arm check against the production map is what says whether that matters.

## Not established by this design

- Anything about the imatrix. The POC measures the sensitivity map only; image activations could shift the per-channel statistics that
  weight rounding without moving a layer ranking. That would need its own capture and a KL or task test.
- Real photographs at other resolutions, multi-image or video inputs, and the served 3-axis positions.
- Whether any sensitivity change helps vision quality; that is the second stage and only runs if the first one proceeds.
- One checkpoint, one sample size (32 sequences per draw), the BF16 source and the allocator at this revision.

## Outcome 2026-12-07

Data: `data/raw/image-calibration/` (Observed; scores only, no image or text). Run: one streamed BF16 pass, 40 layers, 32 sequences
of 512 tokens per arm, 3 seeds, peak 10.8 GB; grader `scripts/image_calib_grade.py`.

**Validity.** The text arm reproduces the production map (Spearman 0.977, threshold 0.9). The plan stage reproduces the shipped oQ4e
(0 of 748 tensors differ). Image positions were present (196 per M sequence). **One check is void:** the three text arms came out
identical (the corpus draw ignores `mx.random.seed`), so rho_TT = 1.0 and the T-versus-T plan difference of 0 are not noise
estimates, they are the same data three times. The M arms differ only in their images (rho_MM 0.998 to 0.999, max relative score
change 1.3%).

**Ranking.** rho_TM = 0.857 to 0.868 over the nine cross pairs, below the 0.9 line. The most sensitive layer is 23 in both arms; layers
22, 25 and 26 stay near the top; layer 39 rises 10 places to second, and layers 3 and 4 move 17 and 15 places (seed 0 text arm against seed 0 mixed arm). Inside arm M, image positions
and text positions rank the layers differently (rho 0.77 to 0.78) and image positions have 1.11 times the text positions' relative
error on average (Observed, one image kind). By the letter of the rule this is **proceed** (rho < 0.9).

**The affine (oQ4e) plan does not move at level 4.** T-versus-M plan difference: 0 tensors in all nine pairs. The control
(`scripts/image_calib_plan_control.py`, `data/raw/image-calibration/plan-control.json`, CPU) shows the oQ4e plan is **identical for the
production map, an inverted map and a flat map** (625 boosts, 0 differing entries). The first version of this section went on to call
image calibration dead for the production line. **That was wrong**, because production is oQ4h-hc8 and its widths come from a second
stage; see the correction below.

**Exploratory, not predeclared, and not a verdict.** At levels 3, 3.5 and 5 the plan does depend on the map (inverting it changes 102,
60 and 177 boost entries). Re-planning at level 3.5 with the text-arm and image-arm maps (measured with the level-4 predicate, not the
3-bit one that level 3.5 would use) changes 15 tensors' bit assignments (`grade-level3.5-exploratory.json`). So image calibration can change
an oQ3.5-class build's allocation; whether that helps vision is untested.

**Not established.** The imatrix path (per-channel statistics that weight rounding) was not measured at all. Real photographs. Sensitivity
scored at the level-3.5 predicate. A seed-to-seed noise floor for the text arm. Whether 15 changed tensors move vision quality.

**Next step if pursued (parked 2026-12-07, not started):** re-score at the 3-bit predicate with a text corpus that really varies with the seed, then a vision
screen (`--tasks vision --n 60`, powered only for large changes) of an oQ3.5h-hc8 re-allocated with the image map against the current one
at the same size.

## Correction and code read, 2026-12-07

Why the oQ4e plan ignores the map (`omlx/oq.py`, Observed in code and in a CPU run): the plan is a fixed ladder, not a skipped branch. For an MoE
the always-on tensors climb `_ALWAYS_ON_LADDER = (3, 4, 5, 6, 8)` one width per round, most sensitive first (`:1732-1768`, ladder `:1266`),
then a sensitivity-capped greedy pass (`:1768-1830`). Routed experts hold almost every parameter and stay at 4 bits, so the 4.8 bpw cap
(`_OQ_BPW_TARGETS[4]`, `:329`) leaves room for the whole trunk: in the level-4 plan 654 of the non-expert tensors reach 8 bits, with
`lm_head` at 6 and one at 4 (CPU count). When every candidate reaches the ladder's top, the order the map imposes cannot change the final
set. It is a saturation, by design of the byte budget, not a defect. It does make the documented sentence "extra bits to the most sensitive
tensors until the level's size budget is used" (`docs/oQ_Quantization.md:80`) misleading for MoE at level 4: the ladder ceiling, not the
budget, ends the pass.

**Production oQ4h-hc8 is not map-invariant.** Its 120 routed-expert widths (91 at 4 bits, 29 at 5) come from `reinvest`
(`omlx/oqh/targets.py:199-248`): the bytes the rotated format frees are spent water-filling the narrowest target first, ties broken by
`_reinvest_rank` and then by layer sensitivity (`:227`). The CPU control: inverting the map changes 22 of 120 targets, a flat map 14.
Anchor: with the recorded production map the plan reproduces the shipped checkpoint's widths on 118 of 120 targets (2 differ, not
explained here) and its 91/29 split exactly.

**Rerun of the rule on the oQh plan** (`grade-level4.json`, key `oqh`): text arm against mixed arm changes **6 of 120** expert widths in all nine
pairs (the 4/5 split stays 91/29, so the size is unchanged). So the proceed stage is not vacuous for production: image calibration moves the
sensitivity ranking (rho 0.86), and through `reinvest` it moves 6 expert tensors by one bit each. Whether 6 one-bit swaps change vision
quality is not established, and a 60-case vision eval cannot see an effect that small (interval about +-11 points); an image-prompt KL
against BF16 would be the instrument. I have not run either; the level-3.5 follow-up was deferred.

**Known defect in this study's seed handling.** The corpus draw reads the module constant `_CALIB_SAMPLE_SEED` (`omlx/oq.py:8605`, used at
`:8793`), not `mx.random.seed`, so the three "seeds" of the text arm drew the same text and the text-arm noise floor in the data above is
void (rho_TT = 1.0, T-versus-T plan difference 0 are one draw counted three times). `scripts/image_calib_sens.py` now sets that constant
per seed; the committed data predate the fix and were not rerun (GPU paused).

## Parked, 2026-12-07

The seed-fixed rerun of the text arm (about 40 minutes of GPU) is parked by decision. Reason: even if the 6-of-120 width change is above the
text-arm noise, it is a one-bit swap on 6 routed-expert tensors at identical size, and the vision eval available here (n=60, about +-11 points)
cannot resolve any effect that small, so the result could not change the production configuration. The text-arm noise floor in the committed
data stays void (three seeds drew one text sample).

Reopen when there is a vision eval with an n large enough to resolve 2 to 3 points, or an image-prompt KL against BF16 on the affected tensors.
