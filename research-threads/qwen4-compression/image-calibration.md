# Does calibrating oQ with image+text inputs change which layers get bits, or vision quality?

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
