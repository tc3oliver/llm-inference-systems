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

## raw/hc-fusion/

| file | rows | what |
|---|---|---|
| `chain-decode1.csv` | 35 | Rows of the rocprofv3 `decode:1` kernel aggregate (8 steps, MTP off, official FP8, one MI300X) for the HC and shared-expert glue kernels, AITER off (`aiter_off`) and on (`aiter_on`): launches per step, microseconds per step, average microseconds, grid, the profile script's op bucket, and the step's kernel time and wall span. Source: the baseline profile directories (`a0-mtp0`, `a1-mtp0`) aggregated by `analyze_profile.py`. Written up in [`../hc-elementwise-fusion.md`](../hc-elementwise-fusion.md). Evidence: Observed (one profiled run per arm, 8 steps; the two arms are not matched in time). |
