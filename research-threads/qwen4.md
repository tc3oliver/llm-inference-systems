# Qwen4-35B-A3B: all threads

Six threads studied this model, all closed. This page only says where each one is and how it ended;
every number below is quoted from the linked page, which is the source.

| question | platform | outcome | thread |
|---|---|---|---|
| How many requests can one Mac serve within a latency target? | M4 Max 64 GB, oMLX | SLO attainment on sustained mixed traffic 0.04 → 0.91, mostly from raising the concurrency setting from 1 to 8 | [qwen4-serving](qwen4-serving/README.md), [final report](qwen4-serving/reports/final-report.md) |
| Where does decode time go on a Mac? | M4 Max, oMLX | the fused MoE path skipped Hadamard-rotated experts; a fork patch decodes them 9% to 10% faster | [qwen4-mac](qwen4-mac/README.md) |
| Does any compression beat plain lower-bit quantization? | M4 Max, oMLX | a 2-bit n-gram table does, on KL at a smaller size; two checkpoints published | [qwen4-compression](qwen4-compression/README.md) |
| What makes it fast on MI300X? | MI300X, vLLM + AITER | AITER and MTP3, both in the official recipe, give nearly all of the gain, about 1.4x on natural text (derived, not a matched pair; F54) | [qwen4-amd](qwen4-amd/README.md) |
| Can an uncensored build keep speed and quality? | M4 Max, oMLX | released on a quality-first decision; 0.951x the decode speed of oQ4e at MTP depth 2 | [qwen4-uncensored](qwen4-uncensored/README.md) |
| Are mlx.fast's context-copy ideas worth porting? | M4 Max, oMLX | no, nothing adopted | [qwen4-mlxfast](qwen4-mlxfast/README.md) |
| Which quantization should a 64 GB Mac serve? | M4 Max 64 GB, oMLX | oQ4e stays; oQ3e is level on quality and saves 2–4 GB, oQ3h fails tool calls (0.790). The gains came from the newer oMLX and the retrained MTP head: 4K decode 134 → 155 tok/s | [qwen4-quant-selection](qwen4-quant-selection/README.md) |

**Articles** (Traditional Chinese):
[Mac and MI300X](https://meowcoder.com/study/261209-qwen4-mac-mi300x/),
[multi-agent serving](https://meowcoder.com/study/261213-qwen4-multi-agent-serving/).

**Before the threads:** [intake plan](qwen4-inference-optimization.md),
[Mac capability inventory](qwen4-mac-capability-inventory.md),
[Hugging Face release survey](qwen4-mac-hf-release-survey.md).

Pull requests and their states are in [`UPSTREAM.md`](../UPSTREAM.md).
