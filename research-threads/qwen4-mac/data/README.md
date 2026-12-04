# Qwen4 Mac thread data

One machine (`platform: apple-m4max`, 64 GB), oMLX `46a31ded`, base model
Qwen/Qwen4-35B-A3B revision `849378c8`. Candidates were built with two local oMLX
patches; `../release/notes-oq3.5h-hc8.md` describes them. Nothing here is smoothed
or back-filled. An unmeasured field is `null`.

## quality/

| file | rows | what |
|---|---|---|
| `oq4e-incumbent.jsonl` | 567 | `evals/` on mlx-community/Qwen4-35B-A3B-oQ4e-mtp (`1818a053`): 564 per-sample scores, 3 summaries (tools n=200, GSM8K n=200, HumanEval+ n=164); greedy, thinking off. |
| `oq3.5e.jsonl` | 567 | Same tasks and settings, oQ3.5e. |
| `oq3.5h-hc8.jsonl` | 567 | Same tasks and settings, oQ3.5h-hc8 (the published arm). |
| `kl-oq4e.jsonl`, `kl-oq3.5e.jsonl`, `kl-oq3.5h.jsonl`, `kl-oq3.5e-hc8.jsonl`, `kl-oq3.5h-hc8.jsonl` | 5 each | `tools/quant_kl` against the streamed BF16 reference: one row per category (code, prose, tool_json, wikitext, 8,176 positions each) plus `all` (32,704). Top-64 plus a tail bucket, so a lower bound on full-vocabulary KL. All five read the same reference cache. |

Summary rows carry Wilson 95% intervals. Per-sample rows hold scores only, not completions.
The `prose` category is generated word sequences, so its top-1 agreement says little.

## raw/

| file | rows | what |
|---|---|---|
| `ple-oq3.5h-hc8.jsonl` | 36 | `harness.run` with `../config/03-ple-offload-grid.yaml` on oQ3.5h-hc8: `qwen4_ple_ssd_offload` off (`resident/*`) vs on (`ssd/*`), 1K/8K/32K prompts, cold and warm, 3 rounds with the arms alternating each round. TTFT and decode come from server timing; `peak_rss_gb` is the server process's RSS sampled every 250 ms (a lower bound on the peak). |
| `mtp-oq3.5h-hc8.jsonl` | 60 | `../config/02-mtp-grid.yaml` on oQ3.5h-hc8: MTP off, adaptive (max depth 3), fixed depth 1/2/3; code and prose prompts at 1K/8K; 256 output tokens, warm cache, c1; 3 rounds with every arm once per round. Acceptance comes from the server's MTP log line (`mtp.*`). Two earlier attempts were discarded and are not here: one read the wrong server log (no acceptance), and one ran the adaptive arm with a fixed depth left set by the previous arm. |

Evidence levels: task scores and KL are **Measured** (same prompts and the same BF16 reference for every
arm; greedy, so not time-dependent); RSS is **Observed**; the ratios quoted in `../release/DECISION-first-release.md`
are **Derived**.
