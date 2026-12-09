# Qwen4-35B-A3B on a Mac: thread index

**Status: closed 2026-12-09 (F32), together with [`../qwen4-compression/`](../qwen4-compression/README.md).** jundot/omlx#5998 is open; states in [`UPSTREAM.md`](../../UPSTREAM.md).

**Article:** [https://meowcoder.com/study/261209-qwen4-mac-mi300x/](https://meowcoder.com/study/261209-qwen4-mac-mi300x/), published 2026-12-09, covers the Mac and MI300X tracks together. Where the article and these files disagree, the files here are correct.

This thread asked two things about Qwen4-35B-A3B on Apple Silicon, served by oMLX on one M4 Max
(64 GB):

1. Can a smaller, Hadamard-rotated (oQh) quantization keep oQ4e's quality on a 32 or 48 GB Mac?
2. Where does decode time go, and what closes the speed gap to oQ4e?

Every topic below has a predeclaration with its reading rule written before the run, and a result
graded against that rule. Results that came out negative, or that answer nothing, are listed with
the rest. Data provenance and row counts are in [`data/README.md`](data/README.md). Where this
thread and a model card disagree, the files here are correct.

Verdicts: **positive** (the rule's effect line was met), **negative** (it was not), **no harm**
(the rule tested for a predeclared cost or interaction, and it did not materialize), **no answer**
(the run failed its own validity check), **not run** (predeclared, never measured, so no verdict),
**pending** (predeclared, not yet graded).

The optimization program stopped on the owner's decision of 2026-12-05.

*Note, 2026-12-05:* the same day, the research program restarted as phase 2, with a new thread,
`research-threads/qwen4-compression/`. Nothing in this thread was re-opened: its verdicts stand as graded.

## Index

**[`FINDINGS.md`](FINDINGS.md) is the running log of results** for this thread and the compression thread, each
with its evidence label and what it could feed (article, OSS model, upstream).
[`article-notes.md`](article-notes.md) outlines the study article from those entries.

| file | what | status |
|---|---|---|
| [`FINDINGS.md`](FINDINGS.md) | findings log, newest first, Mac and compression threads | closed log (F1 to F32) |
| [`article-notes.md`](article-notes.md) | outline for the study article, pointing at the findings that carry each number | notes; article published 2026-12-09 |
| [`decode-path-map.md`](decode-path-map.md) | per-token decode path and unfused ops, from code | source read |
| [`decode-fusion-control.md`](decode-fusion-control.md) | is the oQh gap the skipped routed-decode fusion? | measured (F2) |
| [`oqh-fusion-fix.md`](oqh-fusion-fix.md) | fused one-token and verify-window routed experts for oQh; jundot/omlx#5998 | measured (F3, F4, F10), PR open |
| [`oqh-residual-gap.md`](oqh-residual-gap.md) | what is left after #5998; shared-expert fold; E2 block timing | measured (F5; E2 no answer) |
| [`oqh-topk-fold.md`](oqh-topk-fold.md) | oQh top-k and activation folds | measured, negative (F27) |
| [`fusion-estimate-qsa-ple.md`](fusion-estimate-qsa-ple.md) | gathered-QSA projections, PLE epilogue, QSA dense leftovers | estimate from code, no-go (F26) |
| [`qsa-long-decode.md`](qsa-long-decode.md) | decode step at the QSA block budget | measured (F8) |
| [`hc-floor-mtp.md`](hc-floor-mtp.md) | HC precision floor and MTP-on decode; jundot/omlx#6000 | measured (F1), PR merged |
| [`oqh-vs-oqe-staged-build.md`](oqh-vs-oqe-staged-build.md) | oQ4e against oQ4h-hc8 decode on the staged production build | measured (F28) |
| [`oqh-vs-oqe-quality.md`](oqh-vs-oqe-quality.md) | oQ4e against oQ4h-hc8 quality gates, same build | measured (F29) |
| [`mtp-offload.md`](mtp-offload.md), [`mtp-tuning.md`](mtp-tuning.md), [`concurrency.md`](concurrency.md) | MTP with SSD offload, MTP settings, MTP under concurrency | measured (see Topics) |
| [`ple-table-precision.md`](ple-table-precision.md) | n-gram table precision and KL | measured, negative |
| [`ple-memory-pressure.md`](ple-memory-pressure.md) | SSD n-gram offload under memory pressure | no answer (F7) |
| [`prefill-vs-dense.md`](prefill-vs-dense.md) | Qwen4 prefill against the dense 27B | measured |
| [`prefill-screen.md`](prefill-screen.md) | model settings that might speed up prefill | no answer, closed (F6, F32) |
| [`release/`](release/) | release decisions, card sources, card-claims audit | two checkpoints published |

Data provenance and row counts: [`data/README.md`](data/README.md). The verdict tables by topic follow below.

## Published checkpoints

- [tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp):
  decision in [`release/DECISION-first-release.md`](release/DECISION-first-release.md), card source
  in [`release/notes-oq3.5h-hc8.md`](release/notes-oq3.5h-hc8.md).
- [tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp):
  decision in [`release/DECISION-oq4h.md`](release/DECISION-oq4h.md), card source in
  [`release/notes-oq4h-hc8.md`](release/notes-oq4h-hc8.md).

## Upstream pull requests

State on 2026-12-09 (FINDINGS F30): #5998 open at the time of writing; #6000 and #5930 merged on 2026-12-06.

- [jundot/omlx#5998](https://github.com/jundot/omlx/pull/5998): fused one-token and verify-window
  routed experts for grouped oQh ([`oqh-fusion-fix.md`](oqh-fusion-fix.md)).
- [jundot/omlx#6000](https://github.com/jundot/omlx/pull/6000): pin Qwen4 hyper-connection
  projections to a fused-kernel width ([`hc-floor-mtp.md`](hc-floor-mtp.md)).
- [jundot/omlx#5930](https://github.com/jundot/omlx/pull/5930): pass `trust_remote_code` to the
  oQe refinement tokenizer load (a build fix; [`release/notes-oq4h-hc8.md`](release/notes-oq4h-hc8.md)).

## Topics

### Release and quality

| topic | verdict | file | data |
|---|---|---|---|
| First release: does oQ3.5h-hc8 hold oQ4e's quality at a smaller size? | positive, published | [`release/DECISION-first-release.md`](release/DECISION-first-release.md) | `data/quality/` |
| Second release: is oQ4h-hc8 oQ4e's size with less KL? | positive, published | [`release/DECISION-oq4h.md`](release/DECISION-oq4h.md) | `data/quality/` |
| Card claims: verify or remove each claim; 32 and 48 GB Macs emulated by memory cap | 48 GB rows pass for both models; oQ4h-hc8 does not load at 32 GB; oQ3.5h-hc8 completes 5 of 6 at 32 GB, kept on its card with that completion rate | [`release/card-claims-audit.md`](release/card-claims-audit.md) | `data/raw/memcap/`, `data/quality/vision/`, `data/quality/compat-main/` |
| Same build: is oQ4e worse than oQ4h-hc8 on tools, GSM8K, vision and tools_long? | not worse on all four gates; KL 0.03075 against 0.02820 (not gated). Qualifies oQ4e on the staged build; go-live not decided | [`oqh-vs-oqe-quality.md`](oqh-vs-oqe-quality.md) | `data/raw/staged-build-quality-pair/` |
| Does the n-gram table's precision move KL? | negative: an 8-bit table lowers mean KL by 3.2% (not established as real), inside the "within 10%" reading | [`ple-table-precision.md`](ple-table-precision.md) | `data/quality/kl-oq4h-hc8*.jsonl` |
| Does SSD N-gram Offload stay cheap under real memory pressure? | no answer: the page-in validity check failed in every cell | [`ple-memory-pressure.md`](ple-memory-pressure.md) | `data/raw/ple-pressure/` |

The baseline speed grids behind the cards (MTP depth, PLE offload on and off, the oQ4e pair) are
reported in the two `release/notes-*.md` files. Their data are `data/raw/mtp-*.jsonl`,
`data/raw/ple-*.jsonl` and `data/raw/pair-*`.

### Decode speed

| topic | verdict | file | data |
|---|---|---|---|
| Is oQ4h-hc8's decode gap the skipped routed-decode fusion? | positive: disabling the fusion on oQ4e recovers 83% to 93% of the gap | [`decode-fusion-control.md`](decode-fusion-control.md) | `data/raw/fusion-control/` |
| Does a fused routed path for oQh close the gap? (MTP off) | positive: 9% to 10% faster, 65% of the gap closed | [`oqh-fusion-fix.md`](oqh-fusion-fix.md) | `data/raw/oqh-fusion-fix/` |
| The same one-token path with MTP on | negative: within 0.5% of stock at MTP depth 1 (that verify takes a separate, unfused path is Inferred) | [`oqh-fusion-fix.md`](oqh-fusion-fix.md), follow-up | `data/raw/oqh-fusion-fix-mtp1/` |
| A fused verify window for oQh (MTP on) | positive: 8% faster at MTP depth 1 | [`oqh-fusion-fix.md`](oqh-fusion-fix.md), follow-up 2 | `data/raw/oqh-fusion-fix-window/`, `data/raw/oqh-fusion-fix-head/`, `data/raw/oqh-fusion-fix-rebase/` |
| Does folding the shared expert into the oQh launches close what is left? | negative with MTP off (0.6% and 0.0% at 1K and 8K); no answer with MTP on (the oQ4e control failed in one cell) | [`oqh-residual-gap.md`](oqh-residual-gap.md) | `data/raw/oqh-shared-fold/` |
| E2: chained-graph timing of one oQh block | no answer: the method failed its validity check (it did not reproduce the served fold gain, chains were unstable, the oQ4e fused plan did not engage) | [`oqh-residual-gap.md`](oqh-residual-gap.md) | `data/raw/oqh-block-chain/` |
| Do the oQh top-k fold and activation fold close the gap? | negative (rerun 2026-12-08): the top-k fold gains 1.51% and 1.13% at 1K and 8K on oQ4h-hc8, under the 3% bar; the activation fold failed bit-identity and was not measured; MTP on not run | [`oqh-topk-fold.md`](oqh-topk-fold.md) | `data/raw/oqh-topk-fold/` |
| Does the HC precision floor change decode? | positive: with MTP on, oQ3.5e-hc8 decodes 12.5% faster at 1K and 8.1% at 8K | [`hc-floor-mtp.md`](hc-floor-mtp.md) | `data/raw/hc-floor-pair/`, `data/raw/hc-floor-mtp1/` |
| Does MTP depth 1 keep its gain with the PLE table on SSD? | no harm: offload does not erode the MTP gain (R 1.034 to 1.055); offload costs 6.4% to 7.7% with MTP off and 2.5% to 3.4% with MTP on | [`mtp-offload.md`](mtp-offload.md) | `data/raw/mtp-offload-oq4h-hc8.jsonl` |
| Can MTP settings recover the prose speed-up? | negative: no gain, fixed depth 1 stays best on prose (adaptive ceilings 2 and 3 are 1.9% and 6.3% below it) | [`mtp-tuning.md`](mtp-tuning.md) | `data/raw/mtp-tuning-oq4h-hc8.jsonl` |
| Does MTP depth 1 help or hurt with concurrent requests? | positive: MTP depth 1 stays useful at 4 concurrent requests (aggregate benefit 1.096), with a lead that narrows from 1.30 at one request | [`concurrency.md`](concurrency.md) | `data/raw/concurrency-oq4h-hc8.jsonl` |
| How much of the long-context decode drop is the QSA path switch? | positive: a 3.2% to 3.4% step at the 2048-token block budget, about a fifth of the 1K-to-32K drop; thin margin for oQ4e | [`qsa-long-decode.md`](qsa-long-decode.md) | `data/raw/context-sweep/` |
| Do gathered-QSA projection, PLE epilogue or QSA dense-leftover fusions reach 3%? | no-go on all three: an estimate from code, nothing built | [`fusion-estimate-qsa-ple.md`](fusion-estimate-qsa-ple.md) | — |
| Which of oQ4h-hc8 and oQ4e decodes faster on the staged production build? | oQ4e faster: 4.3% and 3.9% at 1K and 8K with MTP off, 6.9% at 8K with MTP depth 1; 2.9% at 1K with depth 1, no difference at 3% (six-round rerun) | [`oqh-vs-oqe-staged-build.md`](oqh-vs-oqe-staged-build.md) | `data/raw/staged-build-pair/`, `data/raw/staged-build-pair-mtp1-six-rounds/` |

[`decode-path-map.md`](decode-path-map.md) maps the per-token decode path and ranks the unfused ops.
It was read from code, with launch counts estimated, and carries no verdict.

### Prefill speed

| topic | verdict | file | data |
|---|---|---|---|
| How much faster is Qwen4 prefill than the dense 27B? | positive against the plain 27B: cold TTFT ratio 0.14 to 0.17 at 1K to 64K (6x to 7x faster). Against the old production prefill settings (SpecPrefill, approximate, engaged from 32K up on this build; 1K and 8K ran without it): 0.21 to 0.22 at 1K and 8K, no meaningful difference at 32K (0.86), 1.3x faster at 64K (0.79) | [`prefill-vs-dense.md`](prefill-vs-dense.md) | `data/raw/prefill-vs-dense/` |

### Not graded

| topic | state | file | config |
|---|---|---|---|
| Does any model setting speed up prefill? | no answer, closed 2026-12-09 (F32): no valid run. oMLX refused expert offload on oQ4h-hc8, so the screen moved to oQ4e | [`prefill-screen.md`](prefill-screen.md) | `config/09-prefill-screen.yaml` |

## Related

- [`../qwen4-inference-optimization.md`](../qwen4-inference-optimization.md): the intake plan this
  thread ran.
- [`../qwen4-mac-capability-inventory.md`](../qwen4-mac-capability-inventory.md): what oMLX supported
  for Qwen4 at intake.
- [`../qwen4-mac-hf-release-survey.md`](../qwen4-mac-hf-release-survey.md): the Hugging Face market
  survey behind the release choices.
- [`../../docs/negative-results.md`](../../docs/negative-results.md): this thread's negative results,
  next to the program's others.
