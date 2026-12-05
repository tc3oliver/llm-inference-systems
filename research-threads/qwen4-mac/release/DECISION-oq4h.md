# Second release candidate: oQ4h-hc8, predeclared decision rule

Written 2026-12-04, before either arm below was built or measured.

## Why

In the first release, oQh 4-bit routed experts stored 4.02 effective bits/weight against
4.50 for oQ4e's affine 4-bit/group 64 (Derived, from tensor headers), and at level 3.5
Hadamard lowered mean KL by 14% over affine at matched HC setting (Measured). If both
carry over to level 4, an oQ4h checkpoint is smaller than oQ4e and closer to BF16. That
is the hypothesis; neither half is established at level 4.

The first release's imatrix used 128 x 512 calibration tokens; oQ4e's used 1024 x 512.
Part of the KL gap may come from that, so calibration size is a second variable here,
and it gets its own control arm.

## Arms

Same base revision (`849378c8`), oMLX `46a31ded` with the same two local patches as the
first release (refine tokenizer fix, HC 8-bit/g64 floor), MTP and vision kept:

- **oQ4h-hc8-i1024**: level 4, Hadamard, imatrix from 1024 x 512 tokens. The candidate.
- **oQ3.5h-hc8-i1024**: the published recipe with only the imatrix changed. A control
  for calibration size; KL only, unless rule 3 below is met.

Comparison set: oQ4e (`1818a053`), published oQ3.5h-hc8 (128-sample imatrix). Same KL
corpus and BF16 reference cache as `../data/quality/kl-*.jsonl`.

## Rule

1. **Publish oQ4h-hc8-i1024** as `tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp` only if all hold:
   - weights resident with `qwen4_ple_ssd_offload` on are below oQ4e's 22.4 GB;
   - mean KL vs BF16 is at most 1.10 x oQ4e's (0.0308), i.e. at most 0.0339;
   - the quality floor of the first release (GSM8K, HumanEval+, tools inside oQ4e's
     Wilson 95% interval or above, same n, greedy, thinking off);
   - the function checks of the first release (MTP on/off, offload on/off, tool call, image).
2. **Wording.** The card says "closer to BF16 than oQ4e" only if mean KL is lower than
   oQ4e's in the pooled set *and* in every category. Otherwise it says how far behind.
3. **Calibration control.** If oQ3.5h-hc8-i1024's mean KL is at least 10% below the
   published oQ3.5h-hc8's (0.0630) and it passes the quality floor, the published repo
   gets it as a new revision with a changelog entry; otherwise the published weights stay.
4. Numbers on any card come only from runs recorded under `research-threads/qwen4-mac/data/`.

Any change to this rule after measurement starts is recorded below with its reason.

## Changes

**2026-12-04, before any arm was built.** The premise of the calibration control
is wrong. The first release's imatrix metadata records 128 samples *requested* and
1024 *processed*: coverage of routed experts stayed below oMLX's threshold, so the
adaptive collection grew in steps of 128 to its 1024 cap (12 of 31,488 experts
still saw no token). Its calibration size already equals oQ4e's. The
oQ3.5h-hc8-i1024 arm and rule 3 are dropped, and oQ4h-hc8 is built from the same
imatrix cache as the first release, so the only variable against oQ3.5h-hc8 is
the level. The "128 samples" line on the published card was corrected the same day.

## Outcome

Recorded 2026-12-05. Sources: `../data/quality/kl-oq4h-hc8.jsonl`, `../data/quality/oq4h-hc8.jsonl`.

- **Size.** Weights resident with offload on: 20.8 GiB against oQ4e's 20.9 GiB (Derived,
  tensor headers); 4.953 vs 4.958 bits/weight. Below, by 0.1%: the condition is met in
  the letter, and the card calls the two the same size.
- **KL.** Mean 0.0282 against oQ4e's 0.0308, under the 0.0339 limit (Measured). Lower
  on prose, tool_json and wikitext; higher on code (0.0073 vs 0.0070), so rule 2's
  wording does not apply.
- **Quality floor.** tools 0.950, GSM8K 0.970, HumanEval+ 0.915, each inside oQ4e's
  Wilson 95% interval (Measured).
- **Function.** Generation, tool call, streaming and image input answered with offload
  on / MTP off and offload off / MTP fixed depth 1; the server logged both PLE modes and
  MTP drafting (Observed).

All four conditions of rule 1 hold: publish as `tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp`.

Published 2026-12-05 as [tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp)
(commit `e8101ddc`). The speed pair run before publishing found it decodes 12% to 14% slower than oQ4e; speed was not
a condition of this rule, and the card leads with it.

Card updated 2026-12-05 (Hugging Face commit `e9cc4ca1`, README only, weights unchanged): the decode-gap cause
now follows `decode-fusion-control.md` instead of the expert-kernel guess, and the MTP section carries the measured
depth grid and the matched MTP-on comparison with oQ4e. The fork fix in `oqh-fusion-fix.md` is not on the card, since
stock oMLX does not carry it.
