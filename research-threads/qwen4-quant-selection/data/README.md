# Data for qwen4-quant-selection

Everything the README's tables are computed from. No prompts, replies, log lines or machine paths.

| file | what |
|---|---|
| `raw/qs-<label>.jsonl` | one serving run: a record per request and per 30 s memory sample, written by qwen4-serving `benchmarks/loadgen.py` |
| `raw/qs-<label>.checklist.jsonl` | the 11 API checks run with that label (qwen4-serving `benchmarks/qual/qualify_checks.py`) |
| `raw/evals-<task>-qs-<label>.jsonl` | one quality run: a record per item, pass or fail |
| `mtp-quality.csv` | MTP cycles, tokens and acceptance during each quality run, reduced from server counters |
| `agent-tasks.txt` | coding-agent tasks: pass, wall time, tokens and turns per repeat |

Labels: `O`/`N` previous/new build; `P`/`M`/`C`/`H` weights (oQ4e old head, oQ4e retrained head, oQ3e, oQ3h); `Q` a
quality run; `ple` n-gram table on SSD; `d2`/`d3`/`d4` MTP depth; `stab` the stability run; `Pdup` repeats of P
(README, "Errors in the run"); `-r<n>` the round.

Tables: `python3 ../scripts/compare.py raw <label>...`.
