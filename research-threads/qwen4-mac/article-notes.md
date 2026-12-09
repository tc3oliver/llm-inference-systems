# Article notes: Qwen4-35B-A3B on a Mac

Material for a meowcoder.com/study article on the Mac track (this thread and
[`../qwen4-compression/`](../qwen4-compression/README.md)). This page is an outline, not the article. It quotes no
number of its own: each point names the findings in [`FINDINGS.md`](FINDINGS.md) that carry the number, its evidence
label and its data. Where this page and `FINDINGS.md` disagree, `FINDINGS.md` is correct.

Status, 2026-12-09: the article is published at https://meowcoder.com/study/261209-qwen4-mac-mi300x/, as one article with the MI300X track. This outline is kept as written.

## Working title

One 4-bit model, one Mac: where Qwen4's decode time went, and why compression beyond plain quantization did not pay.

## Arc

1. **Two published 4-bit checkpoints, one speed gap.** The rotated oQh build decoded well behind oQ4e. The gap was
   mostly a fused routed-decode path that oQh skipped (F2).
2. **Closing it upstream.** A fused one-token path and a fused verify window for oQh recover most of the gap with MTP
   off and on (F3, F4), and hold after a rebase onto oMLX main (F10). The HC width fix that made MTP-on decode faster
   was merged (F1, F30); #5998 is open (F30).
3. **What is left, and why it was not chased.** The shared-expert fold (F5), the top-k fold (F27) and three further
   fusions estimated from code (F26) each sit under the 3% bar. The QSA block-budget step is real but small (F8).
   Lesson: rank by measured step time before building.
4. **The matched answer on one build.** On the staged production source, oQ4e decodes faster than oQ4h-hc8 with MTP
   off and at 8K with MTP on, and is not worse on four quality gates; KL points the other way (F28, F29).
5. **Compression against the right control.** Every technique was graded against the same-size lower-bit
   quantization. Only the n-gram table's precision won and shipped (F9, F11). Pruning, merging, low-rank, layer skip,
   top-k, DWQ and error compensation lost, tied or produced no candidate (F12 to F17, F21, F24, F25; summary F31).
6. **KL is not the whole quality story.** Builds with acceptable KL lost tools points: the uniform-GDN release
   candidate (F18), the allocator's C1, and GDN at 4 bits, reproduced on a second seed (F22). A KL-and-size objective
   is enough only inside the width-only family (F22).
7. **Instruments that answered nothing.** The SSD offload pressure test (F7), the prefill screen (F6), the first KV
   arms that silently did nothing (F19, then F20), image calibration that the vision eval cannot resolve (F23).

## What not to claim

- That oQ4e is better quality than oQ4h-hc8, or equal: the gates show "not measurably worse", and KL favours
  oQ4h-hc8 (F29).
- A 1K MTP-on speed difference between them: it is under the 3% bar (F28).
- The cause of the remaining oQ4e-to-oQh gap: **Not established** (F5, F27, F28).
- That the four QSA projections cause the long-context step (F8), or any fusion percentage from F26 (not in `data/`).
- That structural compression cannot work here: no recovery training, calibrated 4-bit GDN build or other expert
  count was run (F31).
- That KV quantization saves memory on a served request, or is lossless (F20).
- That #5998 merged: it is open at the time of writing. Check the state before publishing (F30).
- The warm-restart fix for the first prefix restore after a server start: it is an ops qualification record kept
  outside this repository, with no data here. Mention it only as such, with no number and no path.

## Upstream record to cite (state on 2026-12-09, F30)

- **Open:** jundot/omlx#5998 (fused oQh routed experts); jundot/omlx#4461 and #3756 (SpecPrefill fixes from the
  earlier program).
- **Merged:** jundot/omlx#6000 (HC width), jundot/omlx#5930 (oQe refine tokenizer), both 2026-12-06.
- **Not ours:** jundot/omlx#6015 (affine KV on QSA layers); data held as a draft, nothing posted (F20).

## Links the article must carry

Per the repository rules: this thread's [`README.md`](README.md) and [`FINDINGS.md`](FINDINGS.md), the compression
thread's [`README.md`](../qwen4-compression/README.md), [`data/README.md`](data/README.md) and
[`../qwen4-compression/data/README.md`](../qwen4-compression/data/README.md) for provenance, the four published
checkpoints (`tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp`, `-oQ4h-hc8-mtp`, `-oQ4h-hc8-ple2-mtp`, `-oQ3.5h-hc8-ple2-mtp`),
the upstream pull requests above, and the portfolio page. The thread README links back to the article (done,
2026-12-09).
