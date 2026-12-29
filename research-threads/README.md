# Research threads: index

One row per thread, so a new thread has an obvious place to be registered and a closed one
stays findable. [RESEARCH.md](../RESEARCH.md#research-threads-and-candidates) says what each
of the older threads found; this table only says where each one is and what state it is in.
Upstream pull requests from every thread are in [UPSTREAM.md](../UPSTREAM.md).

A thread is a single page until it has data of its own. From then on it is a directory with
the layout described in [the playbook](../docs/new-model-optimization-playbook.md#8-keeping-the-record-cumulative).
Paths are never renamed, so a page that grew into a directory keeps its page.

By model: [Qwen4-35B-A3B](qwen4.md) (six threads), [DeepSeek-V4.1-Flash](deepseek-v41-amd/README.md) (one).

## Thread directories

| thread | platform | status | results log | data |
|---|---|---|---|---|
| [qwen4-mac/](qwen4-mac/README.md) | M4 Max, oMLX | closed 2026-12-09 (F32); F1–F32 | [FINDINGS.md](qwen4-mac/FINDINGS.md) | [data/](qwen4-mac/data/README.md) |
| [qwen4-compression/](qwen4-compression/README.md) | M4 Max, oMLX | closed 2026-12-09 (qwen4-mac F32) | shares [qwen4-mac FINDINGS](qwen4-mac/FINDINGS.md) | [data/](qwen4-compression/data/README.md) |
| [qwen4-amd/](qwen4-amd/README.md) | MI300X (gfx942), vLLM + AITER | closed 2026-12-08 (F59); F1–F59 | [FINDINGS.md](qwen4-amd/FINDINGS.md) | [data/](qwen4-amd/data/README.md) |
| [qwen4-uncensored/](qwen4-uncensored/README.md) | M4 Max, oMLX | closed 2026-12-11 (section 12); model released 2026-12-11 ([HF](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-Uncensored-oQ4e-d5g32)) | [FINDINGS.md](qwen4-uncensored/FINDINGS.md) | [data/](qwen4-uncensored/data/README.md) |
| [qwen4-serving/](qwen4-serving/README.md) | M4 Max, oMLX | closed 2026-12-13; deployed concurrency 8 with jundot/omlx#6376 and #6377 | [final-report.md](qwen4-serving/reports/final-report.md) | [results/raw/](qwen4-serving/results/raw/README.md) |
| [qwen4-mlxfast/](qwen4-mlxfast/README.md) | M4 Max, oMLX | closed 2026-12-23; nothing adopted | [README.md](qwen4-mlxfast/README.md), [CLASSIFICATION.md](qwen4-mlxfast/CLASSIFICATION.md) | [data/](qwen4-mlxfast/data/README.md) |
| [deepseek-v41-amd/](deepseek-v41-amd/README.md) | MI300X (gfx942), vLLM + AITER | in progress; F1–F26, TP4 and TP8 | [FINDINGS.md](deepseek-v41-amd/FINDINGS.md) | [data/](deepseek-v41-amd/data/README.md) |
| [qwen4-quant-selection/](qwen4-quant-selection/README.md) | M4 Max, oMLX | closed 2026-12-29; deployed oMLX `v0.8.10.dev1` and the retrained MTP head, kept oQ4e | [README.md](qwen4-quant-selection/README.md#decision) | [data/](qwen4-quant-selection/data/README.md) |

Finding numbers restart in each results log. Cite a finding from another thread with the
thread name, as in "qwen4-amd F53".

## Single-page threads

| page | status |
|---|---|
| [qwen4-inference-optimization.md](qwen4-inference-optimization.md) | intake plan for Qwen4, kept as written; tracks above |
| [qwen4-mac-capability-inventory.md](qwen4-mac-capability-inventory.md) | source inspection, nothing measured |
| [qwen4-mac-hf-release-survey.md](qwen4-mac-hf-release-survey.md) | desk survey, 2026-12-04 |
| [inference-correctness.md](inference-correctness.md) | open |
| [heterogeneous-compute.md](heterogeneous-compute.md) | open |
| [cross-runtime-observations.md](cross-runtime-observations.md) | open; no controlled comparison exists |
| [background-work-under-foreground-qos.md](background-work-under-foreground-qos.md) | findings of its own |
| [specprefill-draft-cache-reuse.md](specprefill-draft-cache-reuse.md) | mechanism established, fixes merged (oMLX #3840, #3842) |
| [prefix-cache-instance-consistency.md](prefix-cache-instance-consistency.md) | half answered; the original question not established |
| [specprefill-scoring-window-origin.md](specprefill-scoring-window-origin.md) | closed at its design gate (NO-GO) |
| [pcsr-foreground-adoption-grain.md](pcsr-foreground-adoption-grain.md) | three matched pairs |
| [speculative-decoding.md](speculative-decoding.md) | promoted to [EXP-002](../experiments/exp-002-speculative-decoding-economics/), kept as written |
| [specprefill-admission-economics.md](specprefill-admission-economics.md) | recorded candidate, not investigated |
| [pcsr-reproduction-and-evidence-map.md](pcsr-reproduction-and-evidence-map.md) | internal working document, not a result |
