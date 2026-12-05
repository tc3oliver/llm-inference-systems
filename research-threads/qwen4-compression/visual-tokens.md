# Does a smaller image token budget cut TTFT without costing vision score on oQ4h-hc8?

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
Quality on real photographs or documents (the images are synthetic and simple); other models; MTP interaction; peak memory
per arm; whether a pruning method keeps more score than a resize at the same token count; one seed, one build.
