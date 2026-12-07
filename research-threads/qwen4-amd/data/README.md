# Qwen4 AMD thread data

Nothing here is smoothed or back-filled. An unmeasured field is `null`.

## raw/qsa/

The QSA indexer and sparse prefill on gfx942, written up in [`../qsa-gfx942.md`](../qsa-gfx942.md).
Every run used one leased MI300X and a container that saw only that GPU's render node (each
`env` row records `device_count` 1). Image `vllm/vllm-openai-rocm:qwen4` (vLLM
`0.35.0.dev0+g683f0b06219e`, AITER `0.1.29.post1`, torch `2.13.0+rocm10.0.0`), 2026-12-07.

| file | rows | what |
|---|---|---|
| `scorer-gfx942.jsonl` | 37 (1 env, 18 correctness, 18 timing) | `../scripts/qsa/scorer_bench.py` through `run_bench.sh` with the patched `amd/ops/qsa.py` overlaid. Indexer selection (`qsa_select_paged_tokens`: score, top-k, expansion) with an FP8 E4M3FNUZ indexer cache in Qwen4's shapes (4 index heads, d128, ratio 4, 2,048-token budget = 512 blocks, 1,088-token pages), decode rows (one per request, query at position ctx-1). Arm `triton` forces `_use_aiter_mqa` to False (what the unpatched gate returns for FNUZ); arm `aiter` takes AITER's `qsa_paged_mqa_logits`. **Both arms use AITER's `top_k_per_row_decode` in place of vLLM's**, because the image's vLLM C++ extensions carry gfx950 code only (`env.topk_substitute`). Correctness rows: synthetic inputs (`iid` Gaussian, `structured` low-rank keys with near-ties), seeds 0-2, batch 1/8/32 x ctx 8K/32K/128K; fields: logits max abs difference between the two scorers over the visible columns, block-set overlap of each arm with the other and with an fp64 reference top-k, rows whose token sets differ. Timing rows: `iid`, CUDA graph of 10 calls per replay, 6 rounds x 20 replays per arm with the arm order rotated each round in one process; `op` is the whole selection or `logits_only` (the scorer kernel alone). Microseconds per call, median and p10/p90 over the 120 replays. Evidence: Measured (matched in time); correctness Observed on synthetic inputs. |
| `prefill-gfx942.jsonl` | 13 (1 env, 6 correctness, 6 timing) | `../scripts/qsa/prefill_bench.py` (no overlay). Sparse attention for prefill rows in Qwen4's attention shapes (16 Q heads, 2 KV heads, d256, scale 1/16, index width 2051), one request of ctx 8K/32K/128K, `chunk2048` (the last 2,048 rows, prefix ctx-2048) and `full` (ctx rows, no prefix). BF16 K/V, synthetic Gaussian values, synthetic selection (all complete blocks up to 512, else 512 distinct blocks spread over the causal window, plus the open group's tail). Arms: vLLM `qsa_sparse_paged_attention` on the paged cache (`triton`); AITER `qsa_sparse_prefill` on K/V already packed contiguously (`aiter_kernel`); the same after copying the request's K and V out of the paged cache (`aiter_gather`); the copy alone (`gather_only`). Eager, 6 rounds x 5 iterations per arm, order rotated each round; microseconds, median and p10/p90 over 30 calls; host gaps inside the event pair are included. Correctness: 64 sampled rows against an fp32 reference, and the full output of the two arms against each other. Evidence: Measured (matched in time); correctness Observed on synthetic inputs. |
| `prefill-threshold-gfx942.jsonl` | 25 (1 env, 12 correctness, 12 timing) | `../scripts/qsa/prefill_bench.py` on `vllm/vllm-openai-rocm:qwen4-gfx942`, one GPU, 2026-12-07, for the context threshold of the prefill route. Same shapes, arms, timing protocol and correctness checks as `prefill-gfx942.jsonl`; one request of ctx 16K/32K/48K/64K/96K/128K, modes `chunk2048` and `chunk16384` (the last N rows, prefix ctx-N; at ctx 16K `chunk16384` has no prefix). Evidence: Measured (matched in time); correctness Observed on synthetic inputs. |
| `scorer-gfx942-native-topk.jsonl` | 37 (1 env, 18 correctness, 18 timing) | The same script, cases and timing protocol as `scorer-gfx942.jsonl`, run with `--native-topk` on `vllm/vllm-openai-rocm:qwen4-gfx942` (`env.image_id` `ef02453dcb40`), whose vLLM native extensions include gfx942 code: both arms use vLLM's own C++ `top_k_per_row_decode` (`env.topk_substitute` null). The table quoted in `../qsa-gfx942.md`. Evidence: Measured (matched in time); correctness Observed on synthetic inputs. |
| `e2e-extoverlay/decode.jsonl` | 116 (108 request, 8 summary) | `../scripts/qsa/e2e_run.sh` (2026-12-07): Qwen4-35B-A3B-FP8 served on one GPU, stock `qwen4` image with the gfx942 native extensions mounted, `indexer_kv_dtype` fp8, `VLLM_ROCM_USE_AITER` unset, max-model-len 40,960 (`meta.json`). Arm `base` serves the image's `amd/ops/qsa.py`; `patched` overlays it with the one-line gate change. One server start per round, rounds 0-3 = base, patched, patched, base. Per round `decode_client.py`: seeded word-salad prompts of 32,768 tokens (never stored), greedy, `ignore_eos`, 256 output tokens; concurrency 1 (3 requests) and 8 (3 x 8 requests). `request` rows: prompt and completion tokens, TTFT, TPOT (first to last streamed chunk / (n-1)), end-to-end seconds; `summary` rows: median TPOT per round and concurrency. At concurrency 8 TPOT includes the other requests' interleaved prefills (8-34 ms spread). Evidence: Measured (matched in time). |
| `e2e-extoverlay/gsm8k-base.jsonl`, `gsm8k-patched.jsonl` | 51 each (50 sample, 1 summary) | `evals.run --tasks gsm8k --n 50 --seed 0 --no-thinking --max-tokens 1024` against round 0 (base) and round 1 (patched) of the same session. Per sample: score and completion tokens only, no text. Evidence: Observed (one seed, one run per arm). |
| `e2e-extoverlay/meta.json` | 1 | Image, extension overlay, overlay sha1 and serve settings of the `e2e-extoverlay` session. |
| `e2e-prefill-proto/ttft.jsonl` | 48 (40 request, 8 summary) | The gfx942 prefill prototype (`../qsa-gfx942.md`, Prototype), `../scripts/qsa/e2e_run.sh` on `vllm/vllm-openai-rocm:qwen4-gfx942` (`ef02453dcb40`) with the prototype overlaid (`meta.json`: image `amd/qsa.py` plus the call site, and `amd/ops/qsa_aiter_prefill.py`), one GPU, 2026-12-07. Arms differ only in `VLLM_ROCM_QSA_AITER_PREFILL` (`off` 0, `on` 1); rounds 0-3 = off, on, on, off, one server start each. Per round `decode_client.py --max-tokens 1 --conc 1 --reps 5` at 8,192 and 32,000 prompt words (8,192-8,193 and 32,000 tokens; seeded, never stored), max-num-batched-tokens 16,384 (the 32K prompt is two chunks). Row fields as `e2e-extoverlay/decode.jsonl`; `tpot_ms` is null (one output token). The first request of each round and length is a warm-up and is excluded from quoted medians. The server log of each `on` start has the one-time line that the AITER path ran; the `off` logs do not. Evidence: Measured (matched in time). |
| `e2e-prefill-proto/gsm8k-off.jsonl`, `gsm8k-on.jsonl` | 51 each | `evals.run --tasks gsm8k --n 50 --seed 0 --no-thinking --max-tokens 1024` against rounds 0 (off) and 1 (on). Score and completion tokens only. Evidence: Observed (one seed). |
| `e2e-prefill-proto/meta.json` | 1 | Image, overlay sha1s, flag and serve settings of that session. |
| `e2e-prefill-threshold/scenarios.jsonl` | 256 | `../scripts/qsa/e2e_run.sh` + `../scripts/qsa/scenarios_client.py --reps 4` on `vllm/vllm-openai-rocm:qwen4-gfx942` (`ef02453dcb40`), one GPU, 2026-12-07, max-model-len 131,072, max-num-batched-tokens 16,384. Arm `off` serves the image's QSA files; `on` overlays the prototype with the context limit lifted (`meta.json`), so every prefill step takes AITER. Rounds 0-3 = off, on, on, off, one server start each. Modes: `ttft` (1 output token, 8,192/32,000/64,000/128,000-token prompts, rep 0 a warm-up); `mixed` (8 streams of 1,024-token prompts decoding 512 tokens, then one 16,000-token prompt; `long` row TTFT, `decoder` rows TPOT); `prefix` (an 18,000-token prompt sent twice with 64 greedy tokens; `hit` is the second, `same_text_as_cold` compares SHA-256 of the two completions, no text kept). `cached_tokens` is null (the server does not report it); the hit is visible as TTFT. In both `off` rounds the rep-0 `hit` request took cold-prefill time and is excluded from quoted medians. Prompts seeded, never stored. Evidence: Measured (matched in time). |
| `e2e-prefill-threshold/gsm8k-off.jsonl`, `gsm8k-on.jsonl` | 51 each | `evals.run --tasks gsm8k --n 50 --seed 0 --no-thinking --max-tokens 1024` against rounds 0 and 1. Score and completion tokens only. Evidence: Observed (one seed). |
| `e2e-prefill-threshold/meta.json` | 1 | Image, overlay sha1s, rounds and serve settings of that session. |
| `aiter-platform-sweep/sweep1.jsonl`, `sweep2.jsonl`, `sweep3.jsonl`, `sweep4.jsonl` | 105 (1 env, 104 timing), 131 (1, 130), 121 (1, 120), 113 (1, 112) | `../scripts/qsa/platform_sweep.py` through `run_bench.sh` on `vllm/vllm-openai-rocm:qwen4-gfx942` (stock AITER 0.1.29.post1, flydsl 0.5.0), one GPU, 2026-12-07. Times AITER's gfx942 `qsa_sparse_prefill` on packed K/V under `AITER_QSA_PLATFORM` overrides of the shipped `("gfx942", 80)` calibration (`env.configs` maps each name to its override; `default` is none), rotating the configs every round. Per row: ctx, mode (`chunkN` = last N rows, prefix ctx-N), median/p10/p90 µs, `speedup_vs_default` (same round set), `vs_ref_max_abs` against an FP32 reference, `bitwise_equal_default`, `finite`. Sweeps 1-3 vary single fields and pairs; sweep 4 is 28 shapes (ctx 8K-128K x chunks 2,048/4,096/8,192/16,384), 8 rounds x 40 samples, configs `default`, `cand_a`, `cand_a_ur4`, `cand_a_ur6`. Inputs and selections synthetic. Evidence: Measured (matched in time); correctness Observed. |
| `aiter-platform-sweep/sweep4-main.jsonl` | 113 (1 env, 112 timing) | The sweep-4 shapes, rounds and samples rerun with AITER `main` at `f3f7f029a` (its `qsa_sparse_prefill.py`, `kernels/qsa/` and `ops/qsa.py` mounted over the image's AITER; `env.aiter` reports the image's package version) and flydsl 0.5.5, one GPU, 2026-12-07. Configs: `default` (main's shipped 80-CU entry, reused on 304 CUs), `ur4`/`ur5`/`ur6` = `union_min_rows=4096,pack_tokens_per_row=0,union_ratio=4/5/6`. Row fields as the other sweeps. The evidence for the proposed `("gfx942", 304)` entry (= `ur4`). Evidence: Measured (matched in time); correctness Observed on synthetic inputs. |
| `strided2-default-gfx942.jsonl`, `strided2-cand_a-gfx942.jsonl` | 21 each (1 env, 10 correctness, 10 timing) | `../scripts/qsa/prefill_bench.py --pool` on `vllm/vllm-openai-rocm:qwen4-gfx942` with aiter#7556's QSA files (head `206e4190b`) mounted over the image's AITER, plus one local change lifting its gfx950-only strided-K/V rule, and flydsl 0.5.3 (`env.aiter` reports the image's package version). `cand_a` sets `AITER_QSA_PLATFORM` (`env.aiter_qsa_platform`). One GPU, 2026-12-07; ctx 8K/16K/32K/64K/128K, modes `chunk2048`/`chunk16384`, 30 samples per arm, arms interleaved. Arms: `triton`, `aiter_kernel` (packed HK=2), `aiter_gather` (gather + HK=2), `gather_only`, `aiter_pool` (one call per KV head on a per-head paged pool with a slot table), `aiter_kernel_perhead` (one call per KV head on packed contiguous K/V; the control for the split), `slots_only` (slot-table build). Correctness rows: `pool_bitwise_equal_kernel`, `perhead_bitwise_equal_kernel`, errors against the reference. Evidence: Measured (matched in time); correctness Observed on synthetic inputs. |
| `strided-pool-gfx942.jsonl` | 21 (1 env, 10 correctness, 10 timing) | The first `--pool` run, the same setup without the `aiter_kernel_perhead` arm. Superseded by `strided2-default-gfx942.jsonl`; kept as recorded. Evidence: Measured (matched in time). |
| `e2e-prefill-perhead/scenarios.jsonl` | 108 (60 ttft, 48 prefix) | `../scripts/qsa/e2e_run.sh` + `../scripts/qsa/scenarios_client.py --modes ttft prefix --ttft-words 8192 32000 --reps 4` on `vllm/vllm-openai-rocm:qwen4-gfx942` (`ef02453dcb40`, stock AITER), one GPU, 2026-12-07, max-model-len 131,072, max-num-batched-tokens 16,384. Rounds 0-5 = off, gather, perhead, perhead, gather, off, one server start each (`meta.json`). `gather` is the prototype with the context limit lifted; `perhead` makes one HK=1 call per KV head on that head's gathered K/V. Row fields as `e2e-prefill-threshold/scenarios.jsonl`. TTFT rep 0 is a warm-up; prefix `hit` rep 0 is excluded from quoted medians (cold-prefill time in the `off` rounds). Each server log has 18 requests; AITER starts log their path line. Prompts seeded, never stored. Evidence: Measured (matched in time). |
| `e2e-prefill-perhead/meta.json` | 1 | Image, overlay sha1s, rounds, client and serve settings of that session. |
| `e2e-prefill-perhead/pool-fallback-log.txt` | 1 | The one warning line from a server start with the per-KV-head pool overlay and aiter#7556 (locally unlocked for gfx942): the served QSA cache's per-head view and strides, refused as a pool and gathered. Evidence: Observed. |

## raw/fp8-trunk/

The FP8-trunk arm, written up in [`../fp8-trunk.md`](../fp8-trunk.md). Built 2026-12-07 by
`../scripts/make_fp8_trunk.py` from `Qwen/Qwen4-35B-A3B-FP8` revision `4d35041fcd01`; smoke-loaded by
`../scripts/run_smoke.sh` + `../scripts/smoke_fp8_trunk.py` on one leased MI300X whose container saw only
that GPU's render node (`device.count` 1 in every row).

| file | rows | what |
|---|---|---|
| `manifest-trunkA.json`, `manifest-trunkB.json` | 260 / 261 tensors | Per quantized tensor: name, shape, bytes before (BF16) and after (FP8 + float32 `weight_scale_inv`), weight-space relative RMSE and max absolute error of the dequantized weight against the BF16 source; copied and rewritten shard lists; total shard bytes. Evidence: Observed (written by the build). Weight-space error is not a model-quality measurement. |
| `bytes.csv` | 3 | Stored shard bytes (Observed, file sizes) and per-token weight bytes at batch 1, MTP off (Derived: routed experts × 8/256 + every main-trunk BF16/FP8 linear + `lm_head`; gathers counted as zero; component bytes from the official checkpoint's safetensors headers). |
| `smoke.jsonl` | 6 | One row per smoke run (trunkA, trunkB, official control, trunkA with an online `lm_head` override, then trunkA and trunkB again on `vllm/vllm-openai-rocm:qwen4-gfx942`): image digest, vLLM version, load arguments, visible device, vLLM's own "Backends selected" table, per-module class / `quant_method` / weight dtype / scale shape read from the loaded model through `LLM.apply_model`, four greedy completions (max 160 tokens, thinking off) on four synthetic prompts, recorded as length and a 12-hex sha256 only (completion text is not kept, per DATA_POLICY), and the load error if any. `VLLM_ROCM_USE_AITER` unset (vLLM default off). Rows 1-4: stock `qwen4` image with the baseline harness's gfx942 rebuild of vLLM's C extensions mounted, because the image's own carry gfx950 code only; rows 5-6 (`@qwen4-gfx942`): the local image with those extensions built in, nothing mounted. Evidence: Observed. |

Task #13 grading of trunk A against the official FP8 (rules: the Predeclaration in `../fp8-trunk.md`; decision:
`../DECISION-fp8-trunk.md`). Image `vllm/vllm-openai-rocm:qwen4-gfx942`, one leased MI300X per block passed as
its own device nodes (`GPU_DOCKER_ARGS`, bus id checked in a container first), `VLLM_ROCM_USE_AITER` as stated,
2026-12-07. Collected by `../scripts/grade/aggregate.py` from the raw outputs kept outside the repository; scores,
counts and hashes only.

| file | rows | what |
|---|---|---|
| `speed.csv` | 30 | One row per timed `vllm bench serve` run (`../scripts/grade/speed_block.sh`): random dataset, input 1024, output 256, `--ignore-eos`, 32 prompts at c=1 and 64 at c=8, 2 warmups. Both servers resident on the same GPU (`gpu_memory_utilization` 0.45, `max_num_seqs` 32 each), traffic to one at a time, order A O O A A O per concurrency (`order_pos`), bench seed = `order_pos // 2`. `setting`: `aiter0` (AITER unset), `aiter1` (`VLLM_ROCM_USE_AITER=1`), `mtp1-aiter1` (MTP, 1 speculative token, c=1 only). Fields are vLLM's bench result fields. Evidence: Measured (matched in time; one GPU, one session per setting). |
| `tools.csv` | 400 (200 cases x 2 arms) | `evals.run --tasks tools --n 200 --seed 0 --no-thinking --max-tokens 1024`, the same seeded cases for both arms: `score` (name and arguments right), `name_correct`, `malformed_tool_call`, `completion_tokens`. Arms served concurrently on one GPU at concurrency 1 each. Evidence: Measured. |
| `gsm8k.csv` | 2,638 (1,319 x 2 arms) | lm_eval 0.4.13 `gsm8k`, 5-shot, greedy, `local-completions`, `num_concurrent` 16, one arm served at a time on one GPU (`../scripts/grade/gsm8k_serial.sh`): per question, flexible-extract and strict-match `exact_match`, lm_eval's `doc_hash` and `prompt_hash`. Evidence: Measured. A first attempt with both arms served concurrently hung both engines and produced no scores; it is not in this file. |
| `kl-repro.jsonl` | 10 (2 runs x 5 categories) | `../scripts/grade/kl_pair.sh`: trunk A (`A`) and the official checkpoint again (`O`) scored with `vllm-score` at `max_num_seqs` 1 against kl-instrument's `max_num_seqs` 1 reference (`../raw/kl/fp8-reference-meta.json`), in a separate session from `../raw/kl/trunkA-vs-official.jsonl`. Every field except `model` and `seconds` matches that file to the printed precision. Evidence: Measured (reproduction). |
| `grade-summary.json` | 1 | Derived from the three CSVs: per setting and concurrency, mean over reps of the median TPOT and the A/O ratio; tools and GSM8K means, paired discordant counts and exact McNemar p; the binomial SE of O's GSM8K accuracy. |

## raw/gemm-bench/

The skinny-M GEMM microbench, written up in [`../gemm-skinny.md`](../gemm-skinny.md). Script
`../scripts/gemm-bench/skinny_gemm.py` run by `../scripts/gemm-bench/run_bench.sh` in
`vllm/vllm-openai-rocm:qwen4-gfx942` (torch `2.13.0+rocm10.0.0`), one leased MI300X per run passed as its own device
nodes, 2026-12-07. Random weights; no model data.

| file | rows | what |
|---|---|---|
| `skinny-full.jsonl` | 547 (1 meta + 7 shapes x 6 M x 13 schemes) | Per (shape, M in 1, 2, 4, 8, 16, 32, scheme): `us_per_call` (HIP-graph replay over `copies` weight copies spanning >= 2 GiB, 20 replays), `rel_err` against an FP32 reference, `weight_bytes`, `calls_per_token`, `error` (`not applicable` for `pt_wvsplitkq` at M > 4, `us_per_call` null there). Schemes are listed in the script's docstring. Evidence: Measured (one GPU, one session). |
| `skinny-wvsplitkq.jsonl` | 85 (1 meta + 7 shapes x 3 M x 4 schemes) | Same method, M 1, 2, 4, on another GPU: `bf16_vllm`, `pt_wvsplitkq`, `pt_wvsplitkq_nq`, `quant_token`, all in one session so the BF16 row is the matched control for `pt_wvsplitkq_nq`. Evidence: Measured. |

Trunk-per-step sums in `../gemm-skinny.md` are Derived: sum over shapes of `calls_per_token` x `us_per_call`.

## raw/skinny-gemm/

BF16 skinny-GEMM tuning on gfx942, written up in [`../wvsplitk-m8.md`](../wvsplitk-m8.md). Image
`vllm/vllm-openai-rocm:qwen4-gfx942`, official `Qwen/Qwen4-35B-A3B-FP8` revision `4d35041f`, one leased MI300X per
run passed as its own device nodes, 2026-12-07. Scripts in `../scripts/skinny-gemm/`.

| file | rows | what |
|---|---|---|
| `gemm-shapes-mtp0.jsonl`, `gemm-shapes-mtp3.jsonl` | 134 / 361 | `shapes.py`: every dense GEMM call (op, input shapes, count) in one eager in-process generation of 16 tokens at batch 1 and 8, MTP off / k=3, from `torch.profiler` with `record_shapes`. Prompts are token-id sequences; no text. Evidence: Observed. |
| `wvsplitk-sweep-trunk.jsonl`, `wvsplitk-sweep-other.jsonl` | 575 / 657 (incl. 1 meta each) | `sweep.py`: per (shape, tokens N in 1-8, 10, 12, 16, kernel) `us_per_call` and `rel_err` vs FP32: hipBLASLt (`F.linear`), the image's `ops.wvSplitK` (N <= 5), and `wvsk_sweep.cu` (vLLM's wvSplitK templates, YTILE x UNRL chosen at run time). Timing: HIP graph over >= 2 GiB of weight copies, 20 replays. `error` = `wrong result` when rel_err > 0.01 (not timed). Evidence: Measured. |
| `wvsplitk-upstream-patched.jsonl` | 316 (incl. 1 meta) | `sweep_up.py`: the patched upstream launcher (draft on the vLLM fork branch `rocm/gfx942-wvsplitk-6to16`, compiled standalone by `build2.py`) vs the image's `ops.wvSplitK` and hipBLASLt, N 1-8, all 15 shapes. Evidence: Measured. |
| `e2e.csv` | 24 | `e2e_ab.sh`: one `vllm bench serve` run per (config `mtp0`/`mtp3`, arm, concurrency, rep). Arm A = overlay mounted, `VLLM_Q4_SKINNY=0`; B = 1. One server at a time, arm order A B / B A / A B, AITER on, input 1024, output 256, `--ignore-eos`, bench seed = rep. Evidence: Measured (matched in time, one GPU). |
| `e2e-mtp-acceptance.csv` | 6 | Accepted and drafted token totals summed from each `mtp3` server's SpecDecoding log lines (warmup and both concurrencies included). Evidence: Observed. |
| `gsm8k.csv` | 2,638 | lm_eval 0.4.13 gsm8k 5-shot, greedy, `local-completions`, `num_concurrent` 16, overlay mounted, A then B: per question flexible/strict `exact_match`, `doc_hash`, `prompt_hash`. Evidence: Measured. |
| `e2e-fullbuild.csv` | 24 | `../scripts/skinny-gemm/e2e_fullbuild.sh`, aggregated by `agg_fullbuild.py`: one `vllm bench serve` run per (AITER on/off, arm, concurrency 1/8, rep). Arm A = upstream vLLM main `6e6d799e0a93` and B = the vLLM fork branch `rocm/gfx942-wvsplitk-6to16` at `93fedfee4503`, each a full build (`setup.py build_ext --inplace`, gfx942) mounted as the served Python and native code over the `qwen4-gfx942` image. One server at a time on one GPU, order A B / B A / A B per AITER setting, input 1024, output 256, `--ignore-eos`, `--max-num-seqs 32`, bench seed = rep, MTP off. B differs from the final commit `b679d14d` only in two dispatch bounds that change 12288x2048 at 1 row (about 8 us per step from `dispatch-fullbuild-*.jsonl`) and nothing at 8 rows. Evidence: Measured (matched in time). |
| `dispatch-fullbuild-93fedfee.jsonl`, `dispatch-fullbuild-b679d14d.jsonl` | 448 each (224 per tree) | `../scripts/skinny-gemm/dispatch_bench.py`: each tree's `rocm_unquantized_gemm_impl` (upstream main `6e6d799e0a93` vs the branch at the named commit, full builds, AITER on) on the 14 decode GEMM shapes at 1-8 rows, bf16: median us per call of a CUDA graph of 20 calls (50 replays, 5 rounds), the kernel path taken, max abs error vs `F.linear`, and calls per decode step. Two rounds per tree, alternated main, branch, main, branch in one lease. The `93fedfee` run showed 6-row losses on weights of 8M elements or more and 4-5-row losses at 12288x2048, which `b679d14d` removes. Evidence: Measured. |
| `verify-b679d14d-e2e.csv`, `verify-b679d14d-e2e-meta.jsonl` | 8; 11 | Independent verification by a second agent (dispatch-mapper), not the author's build: its own full build of the branch (commit `16fc65e8dedd` in its tree, the 5 changed files byte-identical to `b679d14d`; `_rocm_C` hash in the meta) against upstream main `6e6d799e0a93`. On that build, `test_rocm_skinny_gemms.py` + `test_rocm_unquantized_gemm.py`: 520 passed, 2534 skipped; `-k gfx942`: 90 passed. e2e: one GPU, one server at a time, order A B in each of 4 reps, AITER on, MTP off, c=1, random 1024 in / 256 out, 32 prompts, `--ignore-eos`. One row per bench (median, mean and p99 TPOT, median TTFT, output tok/s); meta = tree hashes and start times. Scores and timings only. Evidence: Measured (matched in time; A always runs first within a rep). |

## raw/kl/ and raw/components/

The quality instrument on this host, written up in [`../quality-instrument.md`](../quality-instrument.md). Image
`vllm/vllm-openai-rocm:qwen4-gfx942` (image id `ef02453dcb40`, vLLM `0.35.0.dev0+g683f0b06219e`), one MI300X per run
leased with `gpu-lease` and passed to the container as its own device nodes only (`GPU_DOCKER_ARGS`), 2026-12-07.
Checkpoint `Qwen/Qwen4-35B-A3B-FP8` revision `4d35041f`. **The reference is this FP8 checkpoint, not BF16.**

| file | rows | what |
|---|---|---|
| `kl/fp8-noise-floor.jsonl` | 30 (6 runs x 5 categories: `all`, `code`, `prose`, `tool_json`, `wikitext`) | `tools/quant_kl` `vllm-score` of the FP8 checkpoint against a FP8 reference taken with `max_num_seqs` 1 (64 sequences x 512 tokens, corpus seed 0, wikitext-2 test slice, k = 64, 32,704 scored positions per `all` row). `model` is the run label. Per run one setting changed: `repeat1-seqs1`/`repeat2-seqs1` none; `eager-seqs1` `enforce_eager`; `seqs8`, `seqs64-a`, `seqs64-b` `max_num_seqs` 8 / 64 / 64. Fields: mean, p50 and p99 of per-position KL_k, top-1 agreement, perplexity of reference and candidate on the same tokens. Candidate log-probs are exact at the reference's 64 ids (`prompt_logprob_token_ids`); KL is a lower bound (see `kl.py`). Evidence: Measured (one corpus, one seed, one GPU). |
| `kl/fp8-reference-meta.json` | 1 | Settings of the reference run. The reference arrays themselves are not kept here (token ids and log-probs, regenerated by `vllm-reference`). |
| `kl/batch-dependence-diag.txt` | 11 lines | Summary lines from two throwaway diagnostic scripts (not kept): the same prompt alone against inside a 64-sequence call, and two identical calls. Evidence: Observed, one session. Header lines say what each line is. |
| `components/fp8-components.jsonl` | 11 | `python -m tools.quant_kl.components` on the FP8 checkpoint: per component, tensor count, stored bytes (safetensors headers, scales included, Observed) and decode bytes per token (Derived: routed experts x 8/256, trunk components in full, `embed` one BF16 row, `mtp` and `vision` zero, `ple` null because its gather size is not derived). |
| `kl/trunkA-vs-official.jsonl` | 10 (2 runs x 5 categories) | `vllm-score` at `max_num_seqs` 1, graphs on, against the official-FP8 reference (`fp8-reference-meta.json`), same settings as the noise-floor repeats: `trunkA` (hf-scout's block-FP8 trunk, `../fp8-trunk.md`) and `official-repeat-a` (the official checkpoint again, KL 0). Evidence: Measured (one corpus, one seed, one GPU). |
| `kl/batch-threshold-diag.txt` | 6 lines | Throwaway-diagnostic summary lines on which batch compositions reproduce the alone result. Evidence: Observed, one session. |
| `kl/layer-divergence-eager.txt` | 16 lines | Per-module forward-hook comparison of one sequence alone against the same sequence inside 2-, 8- and 16-sequence calls (eager, official FP8 checkpoint): first modules whose output sums differ and the relative difference at the end of layers 0, 1, 10 and 39. Summary of a throwaway analysis; the header lines say what is and is not readable. Evidence: Observed (one session). |

## raw/sensitivity/

The component sensitivity sweep, written up in [`../quality-instrument.md`](../quality-instrument.md#component-sensitivity-sweep-fake-quantization-transformers-reference).
`tools/quant_kl/hf_sweep.py` with `fakequant.py`, transformers 5.26.0, one leased MI300X per process (two processes), image
`vllm/vllm-openai-rocm:qwen4-gfx942` used only for its torch/ROCm. The reference is the FP8 checkpoint dequantized to BF16
(experts and PLE table already FP8-rounded), scored at batch 1, 64 sequences x 512 tokens, corpus seed 0, KL over the
whole vocabulary (no top-k approximation), 32,704 positions per `all` row.

| file | rows | what |
|---|---|---|
| `<arm>.jsonl` (22 files) | 5 each (`all` and four categories) | One arm: one component's weights replaced by a fake-quantized copy (quantize then dequantize in torch, everything else untouched), scored against the reference. Fields as in `kl/fp8-noise-floor.jsonl` plus `component`, `option`, `params_changed`, `bits_per_param`, `base_bits_per_param`. `identity` is the unchanged model (KL exactly 0). `noise-*` are controls: relative Gaussian noise on weights; at 2^-12 and 2^-16 the noise is absorbed by BF16 rounding and the weights do not change (KL exactly 0, not a perturbation measurement). Evidence: Measured (one corpus, one seed, one GPU). |
| `options.jsonl` | 16 | `tools/optkit/bit_alloc.py` options format (`component`, `option`, `bytes_delta`, `bytes_basis`, `kl_delta`, `kl_file`) for the 16 arms that change stored bytes. `bytes_delta` is Derived from `params_changed` and bits per parameter against the official checkpoint; nothing was built. `kl_delta` is the arm's KL (the reference is the base). `noise_floor_kl_range` is the spread of the three 2^-9 noise controls. The allocator does not model noise; read `kl_delta` against that range. |
| `kl/gemm-m-dependence.txt` | 2 tables | BF16 `torch.nn.functional.linear` on Qwen4 layer shapes: rows of the M-row product against the M=512 product (bitwise equality) and the hipBLASLt kernel names per M. Random data, one GPU. Evidence: Measured (bitwise comparison). |
| `kl/aiter1-batch-diag.txt` | 1 line | The batch-versus-alone diagnostic with the AITER MoE backend. Evidence: Observed, one session. |

## raw/fmoe-tune/

MoE backend tuning on gfx942, written up in [`../fmoe-tune.md`](../fmoe-tune.md).
- Image `vllm/vllm-openai-rocm:qwen4-gfx942` (id `ef02453dcb40`): the `qwen4` image with vLLM's
  native extensions rebuilt for gfx942 from upstream `5aea30579` csrc. vLLM reports
  `0.35.0.dev0+g683f0b06219e`; AITER `0.1.29.post1`; torch `2.13.0+rocm10.0.0`.
- One leased MI300X per suite, in a container that sees only that GPU's render node.
- Isolation was sampled every 15 s with `amd-smi process`. A row's `isolation` is `CLEAN` when no
  process from another container held more than 256 MB on that GPU during the round.
- 2026-12-07.

Rows are written by [`../scripts/fmoe-tune/collect.py`](../scripts/fmoe-tune/collect.py) from the run
directory. No prompt or completion text is stored: GSM8K rows carry per-item scores and token counts
only, plus the SHA-256 of the raw file they came from.

| file | rows | what |
|---|---|---|
| `serve-aiter-e256k8.jsonl` | 28 (24 `serve`, 2 `gsm8k50_evals_run`, 2 `gsm8k5_lm_eval`) | AITER-on fMoE A/B. Both arms ran with `VLLM_ROCM_USE_AITER=1`. Arm `aiter-default` used the image's default merged AITER fMoE table (3,608 rows). Arm `aiter-tuned` used the same table plus 10 gfx942 decode rows (tokens 1 to 512) tuned here for E256/top-8/I512, FP8 block 1x128. Arms interleaved A B A B A B (`round` 1 to 3) on one GPU, 02:35 to 03:17 UTC. `serve` rows: `vllm bench serve`, random 1,024 in / 256 out, `--ignore-eos`, seed 0, concurrency 1/8/32/128, `--num-prompts` 16 at c1 and 8 x c otherwise; fields as reported by the bench (`output_throughput` tok/s; latency percentiles in ms). GSM8K rows (round 1 only): `gsm8k50_evals_run` is the repository's `evals.run` (50 questions, seed 0, thinking off, max 4,096 tokens); `gsm8k5_lm_eval` is `lm_eval` 0.4.13 `gsm8k`, 5-shot, 1,319 questions, `local-completions` without a chat template. Evidence: Measured (matched in time, 3 repeats per cell); GSM8K one run per arm. |
| `emsort-repro.jsonl` | 21 | Standalone check of three AITER 1-stage fMoE kernels on Qwen4's MoE shape, run through `aiter.fused_moe` ([`../scripts/fmoe-tune/emsort_repro.py`](../scripts/fmoe-tune/emsort_repro.py)). Shape: E256, top-8, hidden 2048, I 512; FP8 E4M3FNUZ weights with per-128x128 scales; bf16 activations; random weights and routing, seed 0. A one-row `AITER_CONFIG_FMOE` table forces the kernel, and the server-style log line confirms it was the one used. Each (kernel, M) ran in its own process, M = 1 to 64. Kernels: `ctrl32x128` (`fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_32x128`, the tuned decode kernel), `flat16x128` (`..._a16_..._1tg_16x128_flat_pf3`) and `emsort16x128` (`..._a16_..._1tg_emsort_16x128_pf3`). `rel_l2_vs_ref` is \|y - ref\|/\|ref\| against an fp32 torch reference built from the dequantized weights. AITER `0.1.29.post1`, isolation CLEAN. Evidence: Observed, synthetic inputs, one run per cell. |
| `llvm-abort-repro.jsonl` | 19 (13 `matrix`, 6 `m8-pair`) | Standalone compile-and-run of vLLM's Triton `fused_moe_kernel`, one config per process with a fresh Triton cache, on Qwen4's TP1 MoE shape (E256, top-8, hidden 2048, N 1,024, FP8 E4M3FNUZ w8a8, block [128,128]); [`../scripts/fmoe-tune/triton_abort_repro.py`](../scripts/fmoe-tune/triton_abort_repro.py). Session `matrix`: M = 16 for 12 configs and M = 4,096 for one. Session `m8-pair` (one GPU, back to back, CLEAN): the three configs that abort at M = 16 (BM128 BN256 w1, G1, BK32/wv0, BK32/wv1, BK64/wv0), run at M = 8 and then at M = 16. `outcome` is `abort` when the process died with the LLVM AMDGPU machine-verifier error (`Bad machine code: Virtual register defs don't dominate all uses`; 4 rows), else `ok` (abort rows were written by the host driver from the process log), with `kernel_us` from `benchmark_moe.benchmark_config` at `num_iters=2` (the full fused-MoE call; a rough time, `null` for aborts). Same image as the rest of this directory, Triton 3.8.0. Evidence: Observed (one run per config; the abort reproduced on the tuning runs' configs). Quoted in `../fmoe-tune.md` and the benchmark_moe pruning PR draft. |

### Triton arm (AITER off), TP1 tuned config

Both files compare the image's default Triton config for this shape against the tuned TP1 file. The image ships no
`E=256,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json`, and the server logs
`Using default MoE config`. The tuned file is the merged output of 16 `benchmark_moe.py --tune` runs (batch 1 to
4,096, sha256 prefix `9d1b0024`), and the server logs `Using configuration from ...` for it. The tuned arm mounts
the file read-only into the image's config directory. `VLLM_ROCM_USE_AITER` is unset in the serving arms and
set to 0 in the microbenchmark, so both run `TritonExperts`.

| file | rows | what |
|---|---|---|
| `serve-triton-e256n512.jsonl` | 28 (24 `serve`, 2 `gsm8k50_evals_run`, 2 `gsm8k5_lm_eval`) | Arms `triton-default` and `triton-tuned`, interleaved A B A B A B (`round` 1 to 3) on one GPU, 08:45 to 09:29 UTC. Fresh server per arm and round. Bench and GSM8K settings are the same as `serve-aiter-e256k8.jsonl` (random 1,024 in / 256 out, `--ignore-eos`, seed 0, c = 1/8/32/128, 16 prompts at c1 and 8 x c otherwise). Collected by `collect.py`. **Caveat:** the server logged a Triton JIT compile during inference 3 to 4 times per server, in both arms. These events fall in the measured windows of round 1 c128 (both arms) and round 3 c1/c8 (tuned). The fmoe-tune page uses the median of the 3 rounds per cell. Evidence: Measured (matched in time, 3 repeats per cell); GSM8K one run per arm. |
| `micro-triton-e256n512.jsonl` | 78 | Kernel microbenchmark: `benchmark_moe.py` without `--tune` (the image's copy with the FP8-dtype and model-list patches), TP1, M = 1 to 4,096 in powers of two. Each row records `kernel_us` as reported (the full fused-MoE call, both GEMMs), plus the config the benchmark used. The `default` and `tuned` arms ran interleaved, 3 reps each, on one GPU, 09:29 to 09:32 UTC, all CLEAN. Collected by [`../scripts/fmoe-tune/collect_micro.py`](../scripts/fmoe-tune/collect_micro.py). Evidence: Measured (synthetic routing, seed 0; matched in time). |
| `profile-moe-decode.csv` | 8 | In-model `fused_moe_kernel` time per decode step, from `rocprofv3 --kernel-trace` on the offline engine of `../scripts/baseline/profile_run.py`: cudagraphs on, 8 recorded steps, `decode:1` and `decode:8`, MTP off, AITER off. Arms `default` and `tuned` ran in order default, tuned, default, tuned on one GPU, 09:53 to 10:03 UTC, all CLEAN ([`../scripts/fmoe-tune/profile-ab.sh`](../scripts/fmoe-tune/profile-ab.sh), aggregated by `../scripts/baseline/analyze_profile.py`). Columns: launches, microseconds per step and per launch, grid, and the step's total kernel time and wall span. The tracer adds time, so the absolute values are upper bounds (see `raw/profile/`). Evidence: Measured (matched in time, 2 runs per arm). |
| `mb-methodology.jsonl` | 141 | Task #36: why `benchmark_moe.py` understates the in-model gain. All rows come from [`../scripts/fmoe-tune/mb_moe.py`](../scripts/fmoe-tune/mb_moe.py), a standalone fused-MoE graph benchmark on the same shape, image and path (`fused_topk` + `fused_experts`, AITER off), with config selection left to vLLM (JSON mounted or not). Each `variant` is one setting of three knobs: weight sets (`layers`), whether all calls in a replay share one routing (`same_routing`), and activation scales (`ascale`). `bm` = 1 weight set, 10 calls, shared routing, static random scales, as `benchmark_moe` does. `bmdyn` = the same with dynamic activation quant. `rot1` = 1 weight set, 10 calls, independent routing per call. `cold` = 40 weight sets of 768 MiB, 40 calls, independent routing. Session `variants` (`../scripts/fmoe-tune/mb36.sh`, 10:18 to 10:27 UTC): arms `default` (no JSON) and `tuned` (the TP1 file), interleaved, 2 reps, M = 1/8/16/128. Session `pick` (`mb36b.sh`, 10:45 to 10:50 UTC): arms `tuned` and `tunedrot`, interleaved, 3 reps, M = 1/4/8. `tunedrot` is the TP1 file with keys 1, 4 and 8 replaced by picks from a tuner variant with per-call routing ([`../scripts/fmoe-tune/benchmark_moe-per-call-routing.diff`](../scripts/fmoe-tune/benchmark_moe-per-call-routing.diff), CLEAN). Row kinds: `timing` (CUDA-event time of one graph replay / calls, median of 50 replays); `kernel_trace` (rocprofv3, 5 replays: mean `fused_moe_kernel` duration of the first GEMM `w1` and second GEMM `w2` per call, and the sum of all kernels per call); `tuner_pick` (the warm-routing and per-call-routing best configs at M = 1/4/8). One GPU, all CLEAN. Evidence: Measured (matched in time). |

## raw/hc-fusion/

| file | rows | what |
|---|---|---|
| `chain-decode1.csv` | 35 | Rows of the rocprofv3 `decode:1` kernel aggregate (8 steps, MTP off, official FP8, one MI300X) for the HC and shared-expert glue kernels, AITER off (`aiter_off`) and on (`aiter_on`): launches per step, microseconds per step, average microseconds, grid, the profile script's op bucket, and the step's kernel time and wall span. Source: the baseline profile directories (`a0-mtp0`, `a1-mtp0`) aggregated by `analyze_profile.py`. Written up in [`../hc-elementwise-fusion.md`](../hc-elementwise-fusion.md). Evidence: Observed (one profiled run per arm, 8 steps; the two arms are not matched in time). |

## raw/moe-glue/

Written up in [`../moe-glue.md`](../moe-glue.md). Image `vllm/vllm-openai-rocm:qwen4-gfx942`, AITER on, one leased MI300X (bus id checked in-container), 2026-12-07.

| file | rows | what |
|---|---|---|
| `speed.csv` | 12 | hf-scout's trunkA served twice on one GPU (`scripts/fusion/ab_block.sh`), arm A `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS` unset, arm B =1, benches alternated A B B A A B at c=1 and c=8 (1,024-token prompts, 256 output tokens, seeds 0 to 2; 32 and 64 requests). One row per bench: median TPOT, median TTFT, output tok/s, mean and p99 TPOT. Evidence: Measured (matched in time). |
| `ab-meta.jsonl` | 2 | Env of each arm, serve arguments, start and end time. |
| `kl-aiter-fse.jsonl` | 15 (3 runs x 5 categories) | `vllm-score` at `max_num_seqs` 1 against the official FP8 reference with AITER on: official, official with the shared-expert fusion flag (refused, same path), trunkA with the flag (engaged). Evidence: Measured. |

## raw/shared-fp8/

Shared-expert-only block-FP8 variant of the official checkpoint ([`shared-expert-fp8.md`](../shared-expert-fp8.md)).
- `speed.csv` (18 rows, one per round x concurrency): arm A = official, AITER on, fusion flag off; arm B = variant,
  AITER on, fusion flag on. Median per round as reported by `vllm bench serve`; aggregation in the doc is the median of 3
  rounds. Evidence: Measured (matched in time: alternating fresh servers on one leased GPU).
- `speed-meta.jsonl`: run settings and bus check.
- `kl.jsonl` (1 row, category all): KL_64 vs the official reference, Measured.
- `eval.jsonl` (4 rows) and `eval-meta.jsonl`: GSM8K n=400 and tool-call n=200 per arm, Wilson CIs.
- `manifest.json` (120 tensors): quantization error per tensor and bytes.
- `fillbuffer-owner.txt` (8 rows): kernel -> enclosing module range counts from the traced run, Observed.

## raw/baseline/

Written up in [`../baseline.md`](../baseline.md). Image `vllm/vllm-openai-rocm:qwen4-gfx942` (`ef02453dcb40`), vLLM
`0.35.0.dev0+g683f0b06219e`, model revision `4d35041f`, one MI300X per run whose container saw only its leased GPU (bus id checked
in-container), 2026-12-07. Scripts: [`../scripts/baseline/`](../scripts/baseline/) (absolute paths replaced by `$WORK` and `$MODELS_DIR`).

| file | rows | what |
|---|---|---|
| `perf-matrix.jsonl` | 90 | One row per `vllm bench serve` run: cell (ISL 1024/8192, OSL 256, concurrency 1/8/32, seed 0/1/2 as repeat, 16/48/128 prompts), config (`tp`, `mtp_k`, `aiter`), client metrics (duration, completed, failed, token totals, request/output/total throughput, mean/median/p90/p99 TTFT, TPOT, ITL, mean/median/p99 E2EL), and for MTP runs `spec` from the server's `/metrics` counter deltas (drafts, draft tokens, accepted tokens, acceptance rate, mean accepted length, accepted per position; `null` when MTP is off). Labels: `a0-mtp0`, `a1-mtp0`, `a0-mtp1`, `a0-mtp3` (18 each: 6 cells x 3 seeds), `a0-mtp0-ctl1` and `-ctl2` (9 each: 3 cells x 3 seeds, MTP-off controls on the GPU that ran the MTP arms, before and after them). All 90 status `ok`, 0 failed requests. |
| `eval.jsonl` | 3 | `evals.run` summaries (MTP off, AITER off): GSM8K n=50 thinking off, GSM8K n=20 thinking on, tool-call n=50. Score, Wilson CI, wall time, completion-token counts only; no prompt or completion text. Run on a GPU shared with other jobs (see `baseline.md`, Failures), so wall times are not performance data. |
| `opdiff.jsonl` | 2 | Native-op registry diff: 294 `torch.ops` names referenced by the image's Python, those absent from the stock extensions (179) and from the gfx942 rebuild (175). |

Aggregation in `baseline.md`: the median over the three seeds of each run's median; the range column is min to max over seeds. The AITER
off/on pair ran on one GPU back to back, not interleaved; the MTP arms and controls ran on another GPU. Not collected:
AITER on with MTP, TP=2. Rows from runs whose container did not see exactly its leased GPU were discarded, not kept. Evidence: Measured (matched
pairs as stated; one session, no cross-day repeat).

## raw/profile/

Written up in [`../kernel-profile.md`](../kernel-profile.md). `rocprofv3 --kernel-trace` with `--selected-regions` on an offline engine
(cudagraphs on), 8 recorded steps per scenario, one MI300X per config (bus id checked), 2026-12-07. Four configs: `a0-mtp0`, `a1-mtp0`,
`a0-mtp1`, `a1-mtp1` (`a` = AITER off/on, `mtp` = speculative tokens). Scenarios: `decode:1`, `decode:8`, `decode:32`, `prefill:8192`.

| file | rows | what |
|---|---|---|
| `kernels-<config>.csv` | 293 / 371 / 300 / 372 (a0-mtp0, a0-mtp1, a1-mtp0, a1-mtp1) | One row per distinct kernel per scenario: launches per step, microseconds per step, average microseconds, share of kernel time, VGPR/AGPR/SGPR, LDS bytes, scratch, workgroup and grid size, op bucket. |
| `ops-<config>.csv` | 48 each | One row per op bucket per scenario: launches and microseconds per step, share, the step's total kernel time, span and launch count. |
| `chain-decode1-a0-mtp0.csv` | 1394 | The ordered kernels of one steady decode step at c=1 (the third recorded step), duration and op bucket. |
| `gemm-shapes.csv` | 14 | The distinct dense BF16 GEMM shapes of one decode step (N, K) with calls per step, BF16 weight bytes, and where the microbench has the shape, its time per call at M=1 and M=8 and the implied bandwidth against 5.3 TB/s. Shapes and counts from `../skinny-gemm/gemm-shapes-mtp0.jsonl` (eager capture, batch 1; counts divided by the 15 decode steps, LM head by 16), times from `../gemm-bench/skinny-full.jsonl` (`bf16_vllm`). Joined by (N, K), not per kernel launch; shapes the microbench lacks are `null`. The profile's 485 launches per step exceed the 444 calls here because some GEMMs launch more than one kernel. Evidence: Observed (shapes), Measured (microbench times). |

The tracer adds time to short kernels (the traced c=1 step spans 7.6 ms against 5.8 ms served), so durations are upper bounds. Op buckets are
name rules, first match wins, and are Inferred from names. No hardware counters were collected: MFMA utilization and bandwidth are not
in these files. Evidence: Measured (kernel durations, one profiled run per config; configs are on different GPUs, not matched in time).

## raw/moe-memset/

Owner and cost of the per-layer memset in decode MoE ([`moe-memset.md`](../moe-memset.md)).
- `speed.csv` (18 rows): official checkpoint, AITER on; arm A default, arm B `AITER_KSPLIT=1`; one server per GPU, ABAB x3.
  Measured. `speed-meta.jsonl`: run settings.
- `kernel-seq.csv` (14 rows): the kernels after the MoE sort for one layer at c=1, default vs `AITER_KSPLIT=1`
  (eager trace, durations in us). Observed.
- `owner-by-module.txt` (8 rows): kernel -> enclosing module range counts. Observed.

## raw/hc-gemm-fusion/

Single-launch HC site prototype vs the AITER two-kernel op ([`hc-gemm-fusion.md`](../hc-gemm-fusion.md)); microbenchmark, no model run.
- `microbench.csv` (6 rows): graph-replayed chain of 78 sites, cold weights, median/min/max us per site by token count. Measured.
- `kernel-duration-m1.csv` (9 rows): rocprofv3 kernel durations at M=1 for the AITER pair and for cumulative cut-down builds of the prototype. Measured.
- `correctness.txt` (5 lines): max abs differences vs the AITER op and an fp32 reference. Measured.
- `single-launch-260block.jsonl` (21 rows: 1 meta, 4 check, 16 time): the second design point, `../scripts/hc-gemm-fusion/hc_fused.cu` (260 blocks, one down row each, one agent-scope atomic arrive per block on a shared epoch counter), run by `../scripts/hc-gemm-fusion/bench_hc.py` on one MI300X (bus id in `meta`). `check` rows per token count (1, 2, 4, 8): max abs and relative error of r2, block input and injection against AITER's fp32 oracle (`gr_combine_and_mix`) for both arms, the fused-vs-AITER comparison, the resident-block capacity, and a 2000-launch publication stress under a side-stream matmul (mismatches against each input's first result). `time` rows: a CUDA graph of 80 sites with distinct weights (692 MB, above the 256 MB memory-side cache; no explicit flush), 20 replays per round, 7 rounds, median us per site, arms in order AITER, fused, AITER, fused. Evidence: Measured (microbenchmark, matched in time within one process).

## raw/combined-stack/

Combined stack on one GPU per block ([`combined-stack.md`](../combined-stack.md)). Arms: 0 = official FP8, upstream vLLM main `6e6d799e0a93` full build, AITER off; 1 = the same, AITER on; 2 = official FP8, vLLM fork branch `rocm/gfx942-wvsplitk-6to16` at `b679d14d` full build, AITER on; 3 = shared-expert FP8 variant S, branch tree, AITER on plus `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`. Every tree is mounted first on `PYTHONPATH` over the `qwen4-gfx942` image, so absolute numbers are not comparable with pages that served the image's own vLLM.
- `speed.csv` (48 rows): `../scripts/combined-stack/stack_ab.sh`, aggregated by `agg_stack.py`. One `vllm bench serve` run per (mode, arm, concurrency, round): random 1,024 in / 256 out, `--ignore-eos`, 32/64/128 prompts at c=1/8/32, bench seed = round, `--max-num-seqs 64`, fresh server per arm and round, arm order 0123 / 3210 / 0123. Mode `mtp0` (36 rows, MTP off, c=1/8/32) and mode `mtp3` (12 rows, MTP k=3, c=1) ran at the same time on two different GPUs; pairs are within a mode only. Columns as reported by the bench (median, mean and p99 TPOT, median TTFT, output tok/s). Evidence: Measured (matched in time within each mode).
- `meta-mtp0.jsonl`, `meta-mtp3.jsonl` (15 rows each): tree commit, dirty-diff hash and `_rocm_C` hash per tree, then arm, checkpoint name, env and start time per server.
- `mtp3-acceptance.jsonl` (12 rows): per mtp3 server, the mean of the runtime's periodic "Avg Draft acceptance rate" log lines (warm-up and bench together; 6-7 intervals). Evidence: Observed; a rough indicator, not a per-request acceptance.
- `quality.jsonl` (13 rows): `../scripts/combined-stack/quality.sh`. KL_64 (`tools/quant_kl vllm-score`, `max_num_seqs` 1, official FP8 reference cache at max_num_seqs 1) for arms 1 and 3, 5 categories each; GSM8K (repo `evals.run`, n=400, seed 0, thinking off, max 1,024 tokens) summary per arm with Wilson CI; one paired row with discordant counts and the exact McNemar p. Scores and counts only. Evidence: Measured (arms run one after the other on one GPU; untimed).
- `meta-quality.jsonl` (5 rows): tree, env and start time per step.

## raw/recipe-mi300x/

Verification of the vLLM recipe change for MI300X (task #30; the recipe branch is in the vLLM fork, not in this repository). Image `vllm/vllm-openai-rocm:nightly-899943466f2da961fc8b31da38a951547966b749`, 1 GPU, TP1, official FP8 checkpoint, MTP3 with FP8 draft lm_head, `--max-model-len auto`, no `--monokernel`, no MXFP4.
- `results.jsonl` (36 rows: 21 for `aiter1` = models, thinking, tool call, image, MTP acceptance, 12 pass-key, GSM8K, 3 bench; 15 for `aiter0` = the same with 6 pass-key rows): arm `aiter1` is the recipe (`VLLM_ROCM_USE_AITER=1`), arm `aiter0` is a reference. Check rows carry flags, token counts and a 12-character output hash, no prompt or completion text. GSM8K rows: 5-shot, 1319 questions, thinking off. Bench rows: `vllm bench serve`, random 1,024 in / 1,024 out, `--ignore-eos`, 2 warm-up requests, one run per cell.
  Evidence: Observed (checks), Measured (GSM8K, bench). The two arms ran on different GPUs at the same time, so the AITER delta is not a matched pair; AITER-off ran pass-key at 2K and 35K only. One run per cell, no repeats. The image check named red, blue and square but not the circle, recorded as `circle_ok: false`.
- (task #31) `ksplit-microbench.csv` (45 rows): `fused_moe` per-call time for M = 1..32 by `AITER_KSPLIT` setting (unset, 1, 2, 4, 8) on the model's MoE shape. Measured.
  `ksplit-e2e.csv` (42 rows): e2e median TPOT, AITER on, `AITER_KSPLIT` unset vs 1, no MTP at c = 2, 4, 8, 16 and MTP k=1 at c = 1, 2, 4; 7 rows with
  `completed` 0 have empty TPOT (server unreachable; in the MTP arm only). Measured.

## raw/mtp/

MTP acceptance variance and the TTFT anomaly ([`mtp-variance.md`](../mtp-variance.md)); `../scripts/mtp/`. Image `qwen4-gfx942`, official FP8, TP1, one server per GPU.
- `acceptance.jsonl` (528 rows): one row per (server tag, pass, prompt), c=1, temperature 0, 256 output tokens, 12 fixed prompts; spec-decode counter deltas, 12-character output hash, no text. Tags: `m3a0-s*` AITER off MTP3 (3 servers x 3 passes), `m3a1-s*` AITER on MTP3 (3 x 3), `m0a0-s1`/`m0a1-s1` MTP off (no acceptance counters), `m0a1x-*` MTP off with one AITER path disabled (2 passes, 12 prompts), `m3a1x-moeoff-s*` (2 x 3), `m3a1x-ksplit1`, `m0a1x-ksplit1` (3 passes). Observed (counters, hashes).
- `ttft-summary.jsonl` (18 rows): `vllm bench serve` summary per cell, random 1,024 in / 256 out, `--ignore-eos`, AITER off, 2 warm-ups; arms `k0`/`k3` fixed lengths, `k0r`/`k3r` `--random-range-ratio 0.5`; prefix-cache hit and query deltas from `/metrics` (hits 0 everywhere). Measured. `k0` and `k3` ran at the same time on two GPUs, each as a fresh server; `k0r`/`k3r` likewise, later. One run per (arm, cell, seed) plus one repeat of c=8 seed 0.
- `ttft-requests.jsonl` (1,120 rows): per-request TTFT, input and output length for every cell above. Measured.
- `f38-repro.jsonl` (12 rows): 6 attempts x 2 images (nightly-899943466f2d, qwen4-gfx942), AITER on, MTP k=1, c=4, 16 requests, official FP8; requests completed, bench exit code, health after the attempt, and counts of completion requests and error lines in the server log. Measured. One server per GPU, each on its own port.
- `f38-collision-timeline.jsonl` (30 rows): finish time (UTC), completed and failed counts of every cell of the two concurrent `ab_seq.sh` jobs (`ksmtp`, 18 cells; `sort`, 12 cells) that shared one port and container name. Observed from result-file times.
