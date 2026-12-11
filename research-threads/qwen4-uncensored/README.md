# Qwen4-35B-A3B uncensored builds: thread index

**Status: closed 2026-12-11 ([`FINDINGS.md`](FINDINGS.md) section 12), started 2026-12-10. Released 2026-12-11:
[`tc3oliver/Qwen4-35B-A3B-Uncensored-oQ4e-d5g32`](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-Uncensored-oQ4e-d5g32), the recipe and its
evidence are in [`FINDINGS.md`](FINDINGS.md) section 11.**

Can an uncensored Qwen4-35B-A3B be served on one M4 Max with the same MTP speed and quality discipline as the stock
build, and does the official 2026-12-07 MTP update help it? The source survey is
[`survey.md`](survey.md); the stock-model work this builds on is in [`../qwen4-mac/`](../qwen4-mac/README.md).

| file | what | status |
|---|---|---|
| [`survey.md`](survey.md) | sources, competing quantizations, MTP versions, runtime support | desk survey, 2026-12-10 |
| [`FINDINGS.md`](FINDINGS.md) | graded results: fidelity, task quality, refusal, memory, speed, the mixed-precision candidates and the release decision | results log |
| [`data/`](data/README.md) | every run record behind the findings, with provenance and row counts | data |
| [`PROGRAM.md`](PROGRAM.md), [`RUNPLAN.md`](RUNPLAN.md) | release rules and run order | plan |
| [`build.md`](build.md), [`mixed-precision-plan.md`](mixed-precision-plan.md) | how each build was made, and the mixed-precision search | method |
| [`quality-plan.md`](quality-plan.md), [`quality-splits.md`](quality-splits.md) | quality suite and the disjoint KL splits | method |
| [`profile-plan.md`](profile-plan.md), [`profile-result.md`](profile-result.md), [`decode-gap.md`](decode-gap.md) | per-block latency map and the decode-gap investigation | partial |
| [`dflash-plan.md`](dflash-plan.md), [`dflash-results.md`](dflash-results.md) | DFlash2 compatibility check | done |
| [`release/`](release/README.md) | card rendering and the upload check | tools |
