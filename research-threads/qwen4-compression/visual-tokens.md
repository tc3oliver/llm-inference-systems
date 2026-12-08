# Does a smaller image token budget cut TTFT without costing vision score on oQ4h-hc8?

**Status (2026-12-07): Graded 2026-12-06: the resize engaged and the 256-px budget cut TTFT; number reading improved at 256 px and count was flat (native-render follow-up confirms). Cause of the number gain not established. Nothing running.**

Written 2026-12-06, before any image was sent. Step 1 (source reading) is done; nothing has been run on the GPU.

## What the vision path does (read from the checkpoint files and the research oMLX source; Observed in the files)

- `preprocessor_config.json`: patch size 16, merge size 2, temporal patch 2, `size.shortest_edge` 65,536 and
  `size.longest_edge` 16,777,216 (these are pixel counts, the Qwen2-VL convention). Vision tower: 27 layers, hidden size
  1,152, output 2,048.
- Image tokens per image = (height/32) x (width/32) after the processor rounds both sides to multiples of 32, so one
  token per 1,024 pixels. A 448 x 448 image is 196 tokens; the floor of 65,536 pixels is 64 tokens (256 x 256); the ceiling
  is 16,384 tokens.
- oMLX exposes no per-request pixel budget for images that I found: `max_pixels`/`min_pixels` appear in
  `omlx/utils/video.py` (video) and as a fallback fix in `omlx/engine/vlm.py` for configs whose value is null (Inferred
  from a search of the research checkout; the grep covered `omlx/**/*.py`). The two real knobs are therefore (a) the client
  resizes the image before sending, and (b) the model directory's `size` fields. This study uses (a): it needs no
  checkpoint copy and no server change.
- The eval's vision images are 448 x 448 synthetic PNGs (count shapes, read digits, name a colour), so the default is 196
  tokens, and the processor floor means the smallest possible budget is 64 tokens, a 3.1x cut.

## Training-free pruning methods and whether a hook is cheap here

One web search (2026-12-06) returned only later papers that describe these methods; none of the four primary papers was
opened, so every line below is **not verified against the source paper** (Inferred, from secondary descriptions):
- ToMe (Bolya et al., ICLR 2023): merges similar tokens by similarity inside a ViT.
- FastV: ranks visual tokens by the attention they receive at a chosen LLM layer and drops low scorers in later layers;
  training-free.
- VisionZip: selects dominant tokens by visual attention at the vision encoder's output and merges the rest into their most
  similar targets by hard assignment; a secondary paper reports it conflicts with the pooling that some VLMs apply.
- PruneVid (2024): splits a video into segments, separates static from dynamic tokens, and prunes both at the input and at
  an LLM layer (a secondary source says layer 10).
My earlier wording that VisionZip ranks by CLS attention is dropped: the secondary sources say only "visual attention".

No pruning arm is run. Reason (Inferred from the source layout, not tested): the processor expands one placeholder per
merged token before embedding, the 3-axis rotary positions are built from that grid, and the prefix cache keys on the
token ids. Removing tokens after the vision tower therefore needs coordinated changes to the placeholder count, the
position ids and the cache key, which is a runtime change, not a hook, and runtime changes do not belong in this
repository. Qwen4's tower also has no CLS token to rank by. If the budget arms show the vision score tolerates fewer tokens,
a matched-count pruning arm becomes a question for the runtime fork.

## Arms (predeclared)

One server start, oQ4h-hc8 (production checkpoint, research build, port 8011), thinking off. A request carries one image
and a one-line question; the same 60 seeded cases (seed 0, 20 per kind) are sent at every arm, the arms **interleaved per
case with the order rotated** so each pair is matched in time. Two warmup cases per arm first (not scored).

| arm | image side | expected image tokens |
|---|---:|---:|
| default | 448 | 196 |
| half | 320 | 100 |
| floor | 256 | 64 |

Resizing is LANCZOS from the 448 render. A 1/4-token arm is not possible below the floor: 224 px would be raised back to
256, so `floor` (64 tokens, 0.33x) is the most aggressive budget the processor allows.

Per request the helper records: correct, kind, `prompt_tokens`, TTFT (first streamed delta of any kind) and total time.
Per arm run it records the peak of wired plus compressor memory sampled at 0.25 s (a system-wide lower bound, one value for
the whole run, so not separable by arm; it is reported once, not per arm).

Second measurement, TTFT only, no score claim: 12 cases at 448, 896 and 1344 px (196, 784, 1,764 tokens; the larger sides
are upscaled from the render, so they add tokens and no information). This shows how TTFT scales when the image is large,
the regime where a budget would matter in practice.

## The rule, fixed before the run

A budget is **useful** if, on the 60-case set, its median TTFT is at least 30% lower than default's **and** its score is
within default's 95% Wilson interval (the arm's point estimate lies inside that interval). The medians are over the 60
matched pairs. A budget that meets only one of the two is not useful. The kind breakdown (count, number, colour) is
reported but is not the rule: with 20 cases per kind the intervals are wide.

## Expectation, stated so it can be wrong

At 196 tokens the image is a small part of the prefill, so TTFT may be dominated by fixed costs (the tower pass, request
handling, the first decode step), and the 30% bar may not be reachable even at 64 tokens. If so the 896/1344 sweep is the
result that matters. Reading digits at 256 px may cost the `number` kind accuracy first.

## Not established by this design

- **The score half of the rule has little power.** At n = 60 a 95% Wilson interval around a score near 0.8 is about +-11
  points wide, so an arm can lose a real ten points of accuracy and still sit inside it. Passing the rule therefore does not
  show that quality was kept; it shows only that a loss larger than the interval was not seen. The rule is left as
  predeclared (added before the run, 2026-12-06); the outcome will report the paired per-case differences next to it.
- Quality on real photographs or documents (the images are synthetic and simple); other models; MTP interaction; peak memory
per arm; whether a pruning method keeps more score than a resize at the same token count; one seed, one build.

## Outcome 2026-12-06

Run: one server start, 60 cases x 3 arms interleaved, about 3 minutes (`data/raw/visual-tokens/score-oq4h.jsonl`, Observed).

**The resize engaged.** Server `prompt_tokens` per arm were 235-245 at 448, 139-149 at 320 and 103-113 at 256. The steps are
96 and 36 tokens, exactly the expected image-token differences (196 to 100 to 64); the remaining 40 tokens are the text and
template, identical across arms. Each arm's `prompt_tokens` is constant within a kind, so no arm silently kept the larger image.
The server counts about 40 more tokens than the expected image-token figure at every side, which the design did not
predict (Observed; the extra tokens are not attributed here).

| arm | image tokens | score (95% Wilson) | median TTFT | TTFT vs default (arm median / paired median) |
|---|---:|---|---:|---|
| default 448 | 196 | 0.733 (0.610-0.829) | 0.343 s | |
| half 320 | 100 | 0.850 (0.739-0.919) | 0.250 s | -27.1% / -26.8% |
| floor 256 | 64 | 0.867 (0.758-0.931) | 0.236 s | -31.2% / -31.0% |

By kind (correct of 20 at 448 / 320 / 256): count 14 / 12 / 12, number 10 / 19 / 20, colour 20 / 20 / 20.

**Rule, applied as written.** 320 does not reach the 30% TTFT cut. 256 reaches it on both the arm medians and the paired
medians, but its score (0.867) lies **above** default's interval (upper bound 0.829), so it is not "within" that interval
as the sentence is worded. The rule's evident purpose is that quality is not lost, and it is not lost here; but the arm does
not satisfy the rule as written, and I do not rewrite the rule after the data. Reported as: the TTFT half is met by 256 only,
the score half is met in intent and fails the letter because the arm scored higher.

**Paired per-case differences** (default right and arm wrong / default wrong and arm right): 320: 2 / 9; 256: 2 / 10. An exact
two-sided sign test on the discordant pairs gives p about 0.065 and 0.039. These are descriptive; no test was predeclared.
The arms did not lose accuracy at this n, and the smaller images scored higher on the `number` kind (10 of 20 at 448 against
19 and 20).

**Why 448 read digits worse is not established.** This is the opposite of the expectation written before the run
(reading digits at 256 px would fail first). No control isolates it: the case images were rendered at 448 and downscaled,
so a resampling or text-size effect on the 448 case is possible, as is chance (the 448 arm is one arm of one seed). It
would need a re-render at each side and more cases.

**TTFT scaling** (`sweep-oq4h.jsonl`, 12 cases per side, medians; prompt tokens 236 / 824 / 1,804): 0.275 s at 448, 0.959 s
at 896, 2.21 s at 1344. Between 896 and 1344 that is about 1.3 ms per prompt token; between 448 and 896 about 1.2 ms. From the
main run, the 448-to-256 step is 0.107 s over 132 tokens, about 0.8 ms per token, which puts the fixed part of a 448 request near 0.15 s
(Derived, two points each, not a fit). So the cut a budget buys grows with image size: at 448 px it saves about 0.1 s,
at 1344 px the same relative reduction would save more than a second (Inferred: extrapolated from two points per side).

**Memory.** The sampled peak wired-plus-compressor figure was 43.7 GB in the scoring run and 45.4 GB in the sweep; the
sampler is system-wide and per run, so it says nothing about the image budget (Not established).

Not established, beyond the design section: that the TTFT cut holds on real photographs or documents (these images are 448 px
synthetic shapes and digits), that a score gain from downscaling generalises, and anything about pruning methods, which
were not run.

## Amendment 2026-12-06, before the follow-up run: native rendering of the `number` cases

The working hypothesis: the 448-reads-digits-worse result most likely comes from the eval rendering, not from the model. The cases were drawn
at 448 and downscaled, so the 448 arm saw a drawing whose digits were 88 px tall, the others saw a resampled one. The follow-up
draws each case **directly at the target side**, every length scaled by side/448 (font size, coordinates, shapes), nothing
resized (`vision_budget.native_case`; at side 448 it is byte-identical to the eval's own render, a unit test checks six cases).
The outcome above and the rule above are unchanged; this is a new question.

- **Cases.** 40 `number` cases (indices 1, 4, ..., 118 of the eval's seed-0 stream, so the first 20 are the cases of the first run)
  and, as a check on another kind, 20 `count` cases (indices 0, 3, ..., 57, the first run's count cases). `colour` is not
  re-run: it was 20 of 20 at every side, a ceiling.
- **Arms.** 448, 320 and 256 px, all in one server start, interleaved per case with rotated order, thinking off, MTP off, as before.
- **Does the gain survive.** The gain is the `number` score at 256 minus the score at 448 (the first run: 20 of 20 against
  10 of 20). It **survives** if, on the native renders, 256 beats 448 on the 40 number cases with an exact two-sided sign test on
  the discordant pairs at p < 0.05. If the difference is in the same direction but p >= 0.05 it is reported as not shown. If
  448 scores as well as or better than 256 it does not survive and the first run's gain is attributed to the resampled
  render (Inferred; the data would not separate that from chance at 20 cases). 320 is reported the same way. The `count` kind
  is reported as a check, no threshold.
- **Not established by this follow-up:** TTFT (it is not re-scored; native images have the same token counts), digits
  other than this font, real photographs.

## Outcome of the native-render follow-up, 2026-12-06

`data/raw/visual-tokens/native-number-oq4h.jsonl` and `native-count-oq4h.jsonl` (Observed). Server `prompt_tokens` were constant per
arm (235, 139, 103 for number; 236, 140, 104 for count), so the three sides were three token budgets again.

| kind (n) | 448 | 320 | 256 |
|---|---:|---:|---:|
| number (40), correct | 20 | 25 | 40 |
| count (20), correct | 14 | 14 | 13 |

**The gain survives the amendment's test.** On the 40 number cases, 256 against 448: 0 cases right at 448 and wrong at 256, 20
cases wrong at 448 and right at 256; exact two-sided sign test p = 0.000002. 320 against 448: 8 against 13, p = 0.38, not shown
(Derived from the rows). The native 448 arm is the eval's own render, so its first 20 cases (10 of 20) are a replicate of the
first run's 448 result; the native 256 arm also reproduces the first run's 20 of 20 on those cases. The first run's gain was
not an artefact of resampling the 448 render at 256 px.

**What the follow-up changes in the first run's reading.** At 320 the first run (resized) scored 19 of 20 on the first 20 number
cases, the native render 14 of 20 (Observed). So at 320 the render did matter, and the resampled image read better than the
natively drawn one; at 256 both agree. This is a difference between two renders of the same case at one side, not explained
here. `count` is flat across the three budgets (14, 14, 13 of 20; no discordant-pair signal), so the number result is not a
general effect of a smaller image.

**Not established:** why digits drawn at the 448 scale are read worse than the same digits at 256 px. Candidates the data do not
separate: the absolute digit size (88 px against 50 px at 256), the token count, and an image-size-dependent weakness in the
vision tower or the prompt format. Whether the effect holds for other fonts or digit strings, and whether 256-px reading
would hold on real photographs, are untested. The TTFT result and the rule's verdict from the first run are unchanged.
