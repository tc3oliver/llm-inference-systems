# Qwen4-35B-A3B compression on a Mac: thread index

**Status: closed 2026-12-09 ([qwen4-mac F32](../qwen4-mac/FINDINGS.md)), together with the Mac thread.**

**Article:** [https://meowcoder.com/study/261209-qwen4-mac-mi300x/](https://meowcoder.com/study/261209-qwen4-mac-mi300x/), published 2026-12-09, covers the Mac and MI300X tracks together. Where the article and these files disagree, the files here are correct.

Phase 2 of the Mac track, started 2026-12-05: can any compression technique beyond plain quantization beat the
same-size lower-bit oQ quantization of Qwen4-35B-A3B on one M4 Max (64 GB)? The desk survey and its ranked shortlist
are in [`survey.md`](survey.md); the speed and quality work this thread builds on is in
[`../qwen4-mac/`](../qwen4-mac/README.md).

**[`../qwen4-mac/FINDINGS.md`](../qwen4-mac/FINDINGS.md) is the running log of results** for both threads; entries
from this thread are marked "(compression thread)" in their titles. The article outline is
[`../qwen4-mac/article-notes.md`](../qwen4-mac/article-notes.md).

| file | what | status |
|---|---|---|
| [`survey.md`](survey.md) | techniques and ranked shortlist for one M4 Max | desk survey; shortlist all run or decided |
| [`ple-precision.md`](ple-precision.md) | n-gram (PLE) table and vision tower precision | measured, PLE2 positive, two checkpoints published (F9, F11) |
| [`reap-pruning.md`](reap-pruning.md) | REAP expert pruning against the same-size control | measured, P25 negative, P19 mixed (F12) |
| [`combo-reap-ple.md`](combo-reap-ple.md) | pruning stacked with PLE2; release gates | measured, not a release candidate (F12) |
| [`expert-pruning-revisit.md`](expert-pruning-revisit.md) | which pruning failures were the runtime's; 224-expert gate | measured, loses to PLE3 on KL (F25) |
| [`expert-merging.md`](expert-merging.md) | merging similar routed experts | gate failed, no arm built (F13) |
| [`low-rank.md`](low-rank.md) | low-rank factors against quantization | measured, negative (F14) |
| [`error-compensation.md`](error-compensation.md) | training-free low-rank error compensation of oQ4e | measured, killed (F21) |
| [`layer-skip.md`](layer-skip.md) | skipping the least sensitive decoder layers | stopped on KL, no speed run (F15) |
| [`topk-reduction.md`](topk-reduction.md) | routing fewer experts per token | measured, negative (F17) |
| [`dwq-feasibility.md`](dwq-feasibility.md) | can DWQ run on this model here? | measured, bounded port for oQ4e only |
| [`dwq.md`](dwq.md) | DWQ on oQ4e at the same size | measured, negative (F16) |
| [`dwq-diagnosis.md`](dwq-diagnosis.md) | why the first DWQ run failed; block-wise and real-text runs | measured, no candidate (F24) |
| [`lora-recovery.md`](lora-recovery.md) | LoRA or QAT recovery at the same size | closed on paper, nothing run |
| [`gdn-bits.md`](gdn-bits.md) | lower-bit GDN projections and a 4-bit `lm_head` | measured, negative on KL (F18) |
| [`gdn-uniform.md`](gdn-uniform.md) | one GDN width per layer; `ple2-u5` release gates | measured, `u5` positive, release gates failed (F18) |
| [`allocator-v2.md`](allocator-v2.md) | speed cost model backtest, C1 gate, GDN width stages 1 and 2 | measured, cost model killed, `gdn4` loss reproduced (F22) |
| [`image-calibration.md`](image-calibration.md) | image+text calibration of oQ | parked (F23) |
| [`kv-state-quant.md`](kv-state-quant.md) | KV and recurrent-state quantization on the stock build | inert, superseded (F19) |
| [`kv-quant-engaged.md`](kv-quant-engaged.md) | affine KV on QSA layers with an upstream patch, to 131K | measured, engages, memory unresolved (F20) |
| [`visual-tokens.md`](visual-tokens.md) | smaller image token budget against TTFT and vision score | measured |
| [`release/`](release/) | card sources and notes for the two PLE2 checkpoints | published |

Data provenance and row counts: [`data/README.md`](data/README.md).
