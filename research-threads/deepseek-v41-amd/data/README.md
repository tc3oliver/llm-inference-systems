# DeepSeek-V4.1-Flash on MI300X: data

Nothing here is smoothed or back-filled. An empty cell was not measured. No prompt or model output
is included. Unless a row says otherwise, runs are from 2026-12-23 and 2026-12-24 (UTC), checkpoint
`deepseek-ai/DeepSeek-V4.1-Flash-1214` at `1589ebaa`, one host with eight MI300X.

| file | rows | what | evidence |
|---|---:|---|---|
| `latency.csv` | 270 | `vllm bench serve`, random prompts, 128 output tokens; medians per round | Measured |
| `natural-text.csv` | 564 | `scripts/checks.py`; decode speed on natural text, one row per round | Measured |
| `concurrency.csv` | 280 | `scripts/sweep.py`; `tok_s` is the median of three rounds, `min` and `max` their range. `replicas_loaded` = `both` when the other half ran the same sweep at the same time | Measured |
| `pauses.csv` | 196 | `scripts/ladder.py`; longest gap between tokens of the running requests while a long prompt arrives. `time_width_seen` 1 is the first time the server meets that step width. Empty gap: no request was decoding | Measured |
| `mixed-load.csv` | 4 | `scripts/soak.py`, 25 minutes. Rows with `empty_answers_counted` 0 come from a script version that skipped empty answers | Observed |
| `retrieval.csv` | 4 | `scripts/needle.py`; key retrieval with a 1,500-token limit | Observed |
| `gsm8k.csv` | 12 | GSM8K, greedy; score only, no text. The TP4 rows and two TP8 rows use the first 400 questions | Observed |
| `logprob-difference.csv` | 66 | `scripts/fidelity.py`; every pair of runs in `gsm8k.csv`, 64 prompts, absolute logprob difference over the common greedy prefix | Derived |
| `weight-loading.csv` | 11 | weight load time by thread setting, two sessions on an unmodified nightly. Empty `load_s`: stopped at `stopped_at_s` | Measured |
| `verify-cost.csv` | 441 | step cost by size as the server measured it at startup and logged it: `verify` by rows, `draft` by requests, ms | Measured |
| `multi-turn.csv` | 20 | `scripts/agent.py`; `ttft_*` and `gap_*` in seconds, `uncached_per_request` in tokens | Measured |
| `slow-path.csv` | 480 | `scripts/slowpath.py`; each mixed step of 30 long prompts per start, sorted by length within a prompt | Measured |
| `long-answers.csv` | 101 | how many long greedy answers ended in a repeating loop or empty at the limit; `scripts/checks.py` (startup check, failed starts included, loops not recorded; text-only servers, so not the image and final runs), `natcheck.py`, `gatecheck.py`, `looprate.py` | Observed |
| `short-prompt.csv` | 16 | `scripts/shortprompt.py`; TTFT with and without one more AITER table row | Measured |
| `image-answers.csv` | 54 | `scripts/vision.py`; generated images with a known answer. `edge` puts the image across token 8192 (not in the build `D` row, see the token columns), `busy_` runs beside six decodes | Observed |
| `image-latency.csv` | 220 | `scripts/imgperf.py`; TTFT and rate by content: `text`, `photo`, `page`, `photo4` (four photos) | Measured |
| `image-pauses.csv` | 30 | `scripts/imgperf.py`; longest gap between tokens of eight decodes while such a request arrives | Measured |
| `steady-load.csv` | 372 | starts on 2026-12-25 and 26 on a second host of the same type; `steady` = `scripts/steady.py`, `steady-mixed` = `scripts/steady2.py`, `steadyhi` = the same as `steady` with 32 to 128 requests and TTFT, `steadyhi2` 128 to 256, `batch` = `scripts/sweep.py` with levels 1 to 64 (the stack13 starts `s13` and `fix2` ran `sweep7.py`, the same file with levels 1, 8, 16, 24, 32, 48, 64; `fix2` is the same code mounted over the stack11 image) | Measured |
| `lone-ttft.csv` | 161 | `scripts/ttft.py`, same host; one request at a time, 12 new prompts per cell, ms | Measured |
| `long-answers-64.csv` | 92 | `scripts/essay*.py`: 64 requests at a time; `essay` has eight prompts 16 times, `essay2` and `essay3` 384 different ones each; a letter at the end is a repeat, `hi` the same with 128 requests | Measured |
| `image-answers-hard.csv` | 72 | `scripts/visionhard.py`, 552 questions per start | Measured |
| `generated-schematics.csv` | 7 | `scripts/schem.py`; correct answers per question type on 16 generated circuit sheets | Observed |
| `mixed-load-images.csv` | 1 | `scripts/soakvl.py`, 25 minutes, one request in five with images | Observed |
| `transcribed.csv` | 8 | eight numbers copied from profiler and kernel-timing output; the traces are not published | Observed |

## Common columns

One server start is one `start_utc` on one set of `gpus`; the two halves sometimes started in the same second. `gpus` 0-3 and 4-7 are the two halves of the host. `adaptive` is
`enable_adaptive_verification`, `wide_tile_prefill` is `VLLM_DSV41_GFX942_PREFILL_WS=1`, `ar_max_128m` is
`AITER_CUSTOM_AR_MAX_SIZE` raised to 128 MiB, `omp1` is `OMP_NUM_THREADS=1`.

| build | contents |
|---|---|
| `v0.33.0` | vLLM v0.33.0 release image |
| `nightly` | vLLM nightly c389fd6fa0, unmodified, without `--monokernel` |
| `stack12+ws257`, `+ws513` | stack12 (F23) with `VLLM_DSV41_GFX942_PREFILL_WS_MIN_ROWS` at that value |
| `+limit128`, `+limit256` | `--max-num-seqs` at that value, 64 otherwise |
| `stack12+experts512+act32+ws513+limit128` | stack13 (F24) |
| `+experts512`, `+act32` | the large-step expert kernel up to 512 rows; the clamped SwiGLU rounded once (F24) |
| `nightly-mono` | the same, TP8, with `--monokernel` |
| `nightly-mono+pausefix` | the same with vllm-project/vllm#77345 |
| `A` | nightly with vLLM #70294, #69290, #75800, #71704, #73473, #75980, #60076, part of #71183, and AITER v0.1.32 with ROCm/aiter#8454; `--monokernel` |
| `A+cta304` | `A` with one CTA per compute unit for K2 |
| `B` | `A` with vLLM #73472 |
| `C` | `B` with the thread's own changes (one-group expert tasks, parallel route stage, tuned draft FFN seam) |
| `C+rows48+pausefix`, `C+rows72`, `C+rows96` | `C` with monokernel steps up to that many rows, and the pause fix where named |
| `C+pausefix`, `D` | `C` with the pause fix, mounted over the image and built in |
| `D+73474` | `D` with vLLM #73474 |
| `D+73474+rows48` | the same with monokernel steps up to 48 rows |
| `D+73474+rows48+single2` | the same; a single request verifies all drafts while that costs less than 2.0 one-row steps (default 1.5) |
| `D+73474+rows48+single2+img` | the same with vLLM #69093, #69849, #74236 and #74567 (its option off) |
| `D+73474+bypass` | `D+73474`, no drafting while the cost tables favour that |
| `C+65512` | `C` with vLLM #65512 ported to TP4 |

Image files have four more columns. `encoder_split` is `--mm-encoder-tp-mode`: `weights` (default) splits the encoder, `images` (`data`) gives
each GPU whole images. `encoder_graph` is `cudagraph_mm_encoder`, `encoder_flash_attn` is `--mm-encoder-attn-backend FLASH_ATTN`,
`image_token_limit` is `vision_max_n_token`. All other files are from servers with `--language-model-only`, except the rows of the `+img` build.

`scripts/` holds the clients. They read the server key from `VLLM_API_KEY` and expect a local server.
