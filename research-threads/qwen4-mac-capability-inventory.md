# Research thread — Qwen4-35B-A3B, Apple Silicon capability inventory

**Status: source inspection only. Nothing here was measured, loaded or run.**
This is step 1 of the
[Qwen4 thread](qwen4-inference-optimization.md): the parameter budget of the two
MLX checkpoints and the runtime paths that could serve them. Every capability
row is labelled **source-established** (read in the runtime source at the
revision below) or **documented** (stated by the runtime's own docs or code
comments, not exercised). No row is **smoke-tested** or **measured**; those
labels belong to later steps.

## Pinned inputs

| Input | Revision |
| --- | --- |
| `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `1818a053e7a73515b84be7661dd628c4db7e375f` |
| `mlx-community/Qwen4-35B-A3B-oQ6e-mtp` | `4d0d781bd280aa98bddad170406e1837d10f01ce` |
| oMLX runtime (`omlx` repository, `upstream/main`) | `46a31ded` |
| mlx-vlm (`origin/main`, "Add Qwen4 and Qwen4-MoE support") | `bb224121` |

Checkpoint facts come from `config.json`, `model.safetensors.index.json` and
`oq_imatrix_report.json` at those revisions. The index carries no per-tensor
sizes, so tensor sizes were read from each shard's safetensors header with a
byte-range request (header only, no tensor data). The header sums reproduce the
index `total_size` to within header overhead (35,215,020,666 of 35,215,477,491
bytes for oQ4e; 48,716,665,466 of 48,717,122,661 for oQ6e), and 3,260 tensors in
both. Both checkpoints share one `config.json` apart from the `quantization`
default (4-bit versus 6-bit).

Target host class for this track: Apple M4 Max, 64 GiB unified memory.

## Architecture (from `config.json`)

`model_type: qwen4_moe`, `Qwen4MoeForConditionalGeneration`; text backbone
`qwen4_moe_text`.

- 40 decoder layers: 30 Gated DeltaNet (`linear_attention`) and 10 QSA
  (`full_attention`), one QSA layer after every three GDN layers.
- Hidden 2048; QSA attention 16 query heads, 2 KV heads (8 query heads per KV
  head), head dim 256, partial rotary 0.25, interleaved MRoPE, `rope_theta` 1e7.
- GDN: 32 value heads, 16 key heads, key/value head dim 128, conv kernel 4,
  `mamba_ssm_dtype` float32.
- QSA indexer: 4 heads, 1 KV head, head dim 128, `indexer_budget` 2048,
  `indexer_compress_ratio` 4. A query therefore attends to its top 512
  four-token blocks plus a 0-3 token causal tail; below 2048 cached tokens the
  layer runs plain attention (`qwen4_gathered_prefill_route` in
  `omlx/memory_monitor.py` requires `cache_tokens + query_tokens > indexer_budget`).
- MoE: 256 routed experts, 8 per token, expert width 512, one shared expert
  (width 512) with a sigmoid gate, on all 40 layers.
- Hyper-connection (HC, "gated residual"): `hc_count` 4 streams, `hc_lowrank`
  256, an attention-side and an MLP-side HC per layer plus one model-level mixer.
- PLE / n-gram embedding: `ple_layer_ids: [2]` (one layer; the tensors live
  under `layers.1`, so the config ids are 1-based, matching `_candidate_keys` in
  `omlx/patches/mlx_vlm_qwen4_exp_compat/virtual_ple.py`). `ngram_size` 3,
  `heads_per_ngram` 8 (16 heads), `split_ngram_parts` 128 shards of 1,250,028 rows
  by 128 elements, 160,003,584 rows and 20.48B parameters in total.
- MTP: one hybrid `full_attention` layer with its own 256-expert MoE
  (`mtp_num_hidden_layers` 1, `mtp_use_dedicated_embeddings` false).
- Vision: 27-layer tower, hidden 1152, patch 16, merged to 2048. Stored in
  BF16, unquantized.
- Vocabulary 248,320; `max_position_embeddings` 1,048,576; untied `lm_head`.

## Parameter groups by bytes

Computed from the tensor sizes above; "bytes" includes quantization scales and
biases. Derived (arithmetic over header sizes).

| Group | oQ4e bytes | oQ4e GiB | oQ4e share | oQ6e bytes | oQ6e GiB | oQ6e share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Routed experts (40 layers x 256) | 18,119,393,280 | 16.875 | 51.45% | 26,172,456,960 | 24.375 | 53.72% |
| PLE n-gram tables (128 shards) | 12,800,286,720 | 11.921 | 36.35% | 17,920,401,408 | 16.690 | 36.78% |
| GDN projections and state params | 1,075,703,040 | 1.002 | 3.05% | 1,075,703,040 | 1.002 | 2.21% |
| Vision tower | 893,142,496 | 0.832 | 2.54% | 893,142,496 | 0.832 | 1.83% |
| MTP head (all tensors) | 510,062,208 | 0.475 | 1.45% | 711,388,800 | 0.663 | 1.46% |
| Embedding (`embed_tokens`) | 540,344,320 | 0.503 | 1.53% | 540,344,320 | 0.503 | 1.11% |
| `lm_head` | 413,204,480 | 0.385 | 1.17% | 540,344,320 | 0.503 | 1.11% |
| HC (gated residual) incl. mixer | 365,084,672 | 0.340 | 1.04% | 365,084,672 | 0.340 | 0.75% |
| QSA attention q/k/v/o and norms | 289,679,360 | 0.270 | 0.82% | 289,679,360 | 0.270 | 0.59% |
| Shared expert and its gate | 129,848,320 | 0.121 | 0.37% | 129,848,320 | 0.121 | 0.27% |
| Router (`mlp.gate`) | 41,943,040 | 0.039 | 0.12% | 41,943,040 | 0.039 | 0.09% |
| PLE projections, conv, norms | 22,397,210 | 0.021 | 0.06% | 22,397,210 | 0.021 | 0.05% |
| QSA indexer | 13,931,520 | 0.013 | 0.04% | 13,931,520 | 0.013 | 0.03% |
| **Total (header sums)** | **35,215,020,666** | **32.797** | | **48,716,665,466** | **45.371** | |

MTP split (same in both checkpoints except experts): routed experts 452,984,832
(oQ4e) / 654,311,424 (oQ6e) bytes, QSA attention and indexer 30,361,088, HC
13,488,128, FC/norm/router 9,981,952, shared expert 3,246,208. The MTP head is
therefore about 89% experts in oQ4e and 92% in oQ6e; its non-expert part is
under 60 MB.

Two things the table makes visible, both Derived:

- Per-token active compute lives in a small fraction of the file. About 88% of
  the oQ4e bytes are routed experts plus the n-gram table, and the n-gram table
  is gathered by row, not multiplied.
- The oQ6e file is 1.38x the oQ4e file, and almost all of the growth is experts
  (+7.50 GiB) and the n-gram table (+4.77 GiB). Everything the decode step reads
  densely (GDN, QSA, HC, shared expert, router) is identical between the two
  except `lm_head`.

## Quantization per group

Read from the `quantization` block of `config.json` (756 per-module entries plus
the global default). Source-established for what the converter wrote; the
runtime reading it back is a separate row below.

| Group | oQ4e (bits / group size) | oQ6e (bits / group size) |
| --- | --- | --- |
| Routed experts (no per-module entry; global default) | 4 / 64 | 6 / 64 |
| PLE n-gram shards (128 modules) | 4 / 32 | 6 / 32 |
| GDN `in_proj_qkv/z/a/b`, `out_proj` (150 modules) | 8 / 64 | 8 / 64 |
| QSA q/k/v/o (40) and indexer `index_qk_proj` (10) | 8 / 64 | 8 / 64 |
| Shared expert gate/up/down (120) | 8 / 128 | 8 / 128 |
| Shared expert gate (40) | 8 / 64 | 8 / 64 |
| HC projections and model mixer (242) | 8 / 64 | 8 / 64 |
| PLE `key_proj`, `value_proj` (2) | 8 / 64 | 8 / 64 |
| `embed_tokens` | 8 / 64 | 8 / 64 |
| `lm_head` | 6 / 64 | 8 / 64 |
| MTP attention, indexer, FC, HC (16) / shared expert (3) | 8 / 64 / 8 / 128 | 8 / 64 / 8 / 128 |
| MTP routed experts | 4 / 64 | 6 / 64 |
| Router, GDN conv1d / A_log / dt_bias / norms | BF16, unquantized | BF16, unquantized |
| Vision tower | BF16, unquantized | BF16, unquantized |

The n-gram group size of 32 is deliberate in the converter: `omlx/oq.py`
(`_QWEN4_EXP_NGRAM_GROUP_SIZE`, `_offload_table_bits`) quantizes the table
outside the level's bit budget at `max(base bits, minimum table bits)`. Rows are
128 elements wide here (4 groups of 32).

Calibration provenance, from `oq_imatrix_report.json` (Observed in the report,
not re-run): imatrix over 1,024 samples of 512 tokens from a code and
multilingual set, 785 entries, 744 applied. Three entries had no imatrix
(`lm_head` and the two model-level HC mixer projections). `coverage_sufficient`
and `collection_sufficient` are both `false`; 12 of 31,488 (module, expert)
entries received zero calibration tokens. The oQ6e report shows
`cache_reused: true`, so both checkpoints share one calibration set.

## Residency arithmetic (Derived, from `omlx/patches/mlx_vlm_qwen4_exp_compat/residency.py`)

The runtime's own estimator takes checkpoint bytes times 1.05 as the resident
size, and removes the bytes of every tensor whose key contains `.ngram_embedding.`
for the mmap size.

| | oQ4e | oQ6e |
| --- | ---: | ---: |
| Checkpoint bytes (index `total_size`) | 35,215,477,491 (32.80 GiB) | 48,717,122,661 (45.37 GiB) |
| n-gram table bytes | 12,800,286,722 | 17,920,401,410 |
| Resident estimate (x1.05) | 36.98 GB | 51.15 GB |
| PLE-on-SSD (mmap) estimate | 23.54 GB | 32.34 GB |

On a 64 GiB host (68.7 GB), the resident oQ6e estimate leaves about 17.6 GB for
everything else before any memory-guard headroom; the oQ4e estimate leaves
about 31.7 GB. Whether either is admitted depends on the configured memory
ceiling, which is not read here.

Per-token and per-session cache sizes (Derived, assuming BF16 K/V and FP32 GDN
state; the runtime estimator `estimate_qwen4_exp_kv_bytes_per_token` in
`omlx/memory_monitor.py` prices QSA K/V plus one raw index key plus three int64
MRoPE coordinates per layer):

- QSA: 2,328 bytes per token per layer, 23,280 bytes per token over 10 layers.
  That is 2.84 GiB at 128K tokens, 5.68 GiB at 256K, 22.7 GiB at 1,048,576.
- GDN: one recurrent state per layer of 32 x 128 x 128 FP32 = 2 MiB, 60 MiB over
  30 layers, plus about 1.4 MiB of conv state; constant in context length.

## Capability matrix

Path = the code that implements it. Toggle = the exact name that turns it on or
off; "none" means no setting exists and the path engages by itself when its
eligibility check passes. Default is the value at `upstream/main`. Hardware
column: **NAX** is the M5-generation tensor unit
(`is_nax_available` in `omlx/custom_kernels/quant_matmul/fast.py`, "stock MLX
will dispatch to the M5 tensor-unit (NAX) kernels"); the target host class here
is M4 Max, so NAX rows are expected not to engage. That expectation comes from
the source comment, not from a hardware query on this machine.

Paths below live under `omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/`
unless a full path is given; abbreviated as `vendor/`.

| Path | Source and function | Toggle | Default | Label |
| --- | --- | --- | --- | --- |
| Model registration (`qwen4_moe` served by the vendored `qwen4_exp` module) | `omlx/patches/mlx_vlm_qwen4_exp_compat/__init__.py` `apply_mlx_vlm_qwen4_exp_compat_patch`; `omlx/model_settings.py` `QWEN4_EXP_MODEL_TYPES` | none | always for these model types | source-established |
| QSA indexer scores (native Metal) | `vendor/qsa_fast.py` `_NATIVE_QSA_SCORE_*`, `_NATIVE_SCORE_MIN_ROWS = 32`; kernels in `omlx/custom_kernels/sparse_index/` | none (auto; process-level disable after a failed first use) | on from 32 query rows | source-established |
| QSA top-k (native Metal) | `vendor/qsa_fast.py` `_NATIVE_QSA_TOPK_*`, `_NATIVE_TOPK_MIN_ROWS = 8` | none | on from 8 rows | source-established |
| QSA sparse main attention (native Metal) | `vendor/qsa_fast.py` `_NATIVE_QSA_MAIN_*`, `_NATIVE_MAIN_MIN_ROWS = 24`, `_SPARSE_GQA_QUERY_HEADS = {16, 24}`; `omlx/custom_kernels/attention/fast.py` `sparse_gqa_attention` | none | on from 24 rows; 16 query heads is in the supported set | source-established |
| QSA main attention (NAX tensor unit) | `vendor/qsa_nax.py` `nax_available`, `PV_MODE = "half2"` | none | engages only with NAX | source-established; not expected on M4 Max |
| Sparse prefill route selection | `omlx/memory_monitor.py` `qwen4_gathered_prefill_route`, `_QWEN4_GATHERED_MIN_QUERY_TOKENS = 16`; `vendor/language.py` `Qwen4ExpAttention._gathered_text_prefill_eligible` | none | gathered for text, B=1, >= 16 query tokens and cache > 2048 | source-established |
| Dense-arm decode and verify attention rows (fused Metal) | `vendor/attn_fused.py` `ready`, `rows_available`, `row_plan` | none | requires GPU class suffix `d`, not g13/g14, `heads/kv_heads` >= 6 and even; see risk 1 | source-established |
| GDN decode and prefill kernels | `omlx/patches/qwen35_gdn_prework.py` (`_QWEN4_DECODE_KERNEL`, `_QWEN4_PREFILL_ENABLED = True`, `_QWEN4_PREFILL_MIN_ROWS = 64`); class `Qwen4ExpGatedDeltaNet` in `vendor/language.py` | none (module constants) | on | source-established |
| GDN verify with per-step recurrent states | same patch module, "B1 speculative verify" route; `LanguageModel.rollback_speculative_cache` in `vendor/language.py` | follows `mtp_enabled` | off | source-established |
| HC fused decode and prefill (Metal) | `vendor/hc_fused.py` `enabled`, `write_enabled`, `_quantized_ok` (group size 32 or 64, 4/5/6/8-bit, affine, 4 streams) | none; logs "fused hyper-connection kernels not used" if ineligible | on when eligible | source-established |
| HC prefill projections (NAX) | `vendor/hc_prefill_nax.py`; first call bit-compared to the MLX path, falls back for the process on mismatch | none | engages only with NAX | source-established; not expected on M4 Max |
| HC one-dispatch input projection | `vendor/hc_projection.py` | none | on when eligible | source-established |
| MoE routed experts (stock `SwitchGLU`, gate/up fused into one `gather_qmm`) | `omlx/patches/qwen35_moe_gate_up.py` (`_FAMILY_TOKENS` includes `qwen4_exp`) | none | on after load | source-established |
| MoE expert offload (stream experts from safetensors) | `omlx/patches/moe_expert_offload.py`; eligibility `omlx/patches/moe_offload_compat.py` `moe_offload_compatibility` (accepts `qwen4_moe`, affine 2-8 bit) | `moe_expert_offload_enabled`, `moe_expert_offload_resident_fraction` | False, 0.25; MTP head stays resident | source-established; costs decode speed per `docs/experimental/MoE_Expert_Offload.md` (documented, other models) |
| Wide prefill step (8192 tokens) | `omlx/scheduler.py` `_detect_qwen4_wide_prefill_step`, `_QWEN4_WIDE_PREFILL_STEP` | none | needs the native attention extension and either offload active or NAX with >= 64 GiB | source-established |
| PLE resident table | `vendor/language.py` `ShardedEmbedding`, `fuse_resident_ple_embeddings` | `qwen4_ple_ssd_offload = False` | resident when settings exist | source-established |
| PLE SSD offload (mmap row gather) | `vendor/language.py` `DiskBackedShardedEmbedding`, `_SafeTensorMMap`, `configure_ple_runtime`; policy `omlx/engine_pool.py` `_qwen4_ple_offload_status` | `qwen4_ple_ssd_offload`; forced on when resident estimate exceeds the memory ceiling and mmap fits | False | source-established; engine log states "roughly 2.5x slower than a resident load" (documented, not measured here) |
| PLE look-ahead gather | `vendor/language.py` `LanguageModel.prefetch_ple`, `ple_gathers_ahead`; `__init__.py` `_prompt_with_ple_lookahead` | none | on with mmap mode | source-established |
| PLE runtime mode selection | `resolve_ple_runtime_mode`: `auto` picks mmap when checkpoint bytes > 70% of physical memory | `auto` is reached only when settings are `None`; with settings the loader passes `mmap` or `resident` (`omlx/utils/model_loading.py`) | resident | source-established |
| MTP (Lightning MTP, embedded head) | `omlx/utils/model_loading.py` Qwen4 branch; `vendor/language.py` `Qwen4ExpMTPModule`, `mtp_forward`; `omlx/patches/mlx_lm_mtp/batch_generator.py` (`_omlx_mtp_row_exact_verify`) | `mtp_enabled`, `mtp_adaptive_max_depth`, `mtp_fixed_depth`; exclusive with `dflash_enabled` | False; depth 3 when unset; runtime ceiling `MAX_LIGHTNING_MTP_DRAFT_TOKENS = 8` | source-established |
| MTP prefix snapshot sidecar | `omlx/cache/prefix_cache.py` `_MTP_PREFIX_SNAPSHOT_MAX_ENTRIES = 4` | none | 4 entries | source-established |
| Prefix cache with QSA state | `omlx/cache/type_handlers.py` `Qwen4QSAKVCacheHandler`, `Qwen4QSAQuantizedKVCacheHandler`, `Qwen4BatchQSAKVCacheHandler` (K/V, `index_keys`, `index_position_ids` per block) | `CacheSettings.enabled` | True | source-established |
| Prefix cache with GDN state | `CacheSettings.gdn_ssd_split_enabled`, `gdn_ssd_pending_max_size`, `gdn_sidecar_state_dtype` in `omlx/settings.py`; ArraysCache snapshots in `omlx/cache/prefix_cache.py` | `gdn_ssd_split_enabled` | None (auto: SSD sidecar when SSD cache on), 512MB pending, fp32 | source-established |
| Paged SSD and hot cache tiers | `omlx/settings.py` `CacheSettings` | `ssd_cache_dir`, `ssd_cache_max_size`, `hot_cache_max_size`, `hot_cache_write_through` | default dir, `"auto"`, `"0"` (hot tier off), False | source-established |
| KV compression for QSA | `QSAQuantizedKVCache` in `vendor/language.py` | `turboquant_kv_enabled`, `turboquant_kv_scheme`, `turboquant_kv_bits`, `turboquant_skip_last` | False, `turboquant`, 4, True | source-established; whether the indexer keys are also compressed is not read |
| SpecPrefill | `omlx/specprefill/`, `omlx/patches/specprefill.py` | `specprefill_enabled`, `specprefill_draft_model`, `specprefill_keep_pct`, `specprefill_threshold` | False, none, 0.2, 8192 | source-established that nothing there names Qwen4; applicability not established (risk 5) |
| A8 prefill (INT8 activations) | `omlx/model_settings.py` `oq_a8_model_supported` (accepts `qwen4_moe`); `omlx/patches/m5_gather_qmm_a8.py` `_MEASURED_FAMILIES = ("qwen4_exp",)` | `a8_prefill_enabled`, `a8_prefill_min_tokens` | None (off), 128 | source-established; documented as a speed-up only on M5-series, and it changes numerics |
| Packed multi-request prefill | `omlx/prefill/packed.py` `_qwen4_exp_mixers` (registers GDN, QSA attention, PLE) | none | per scheduler | source-established |
| Prefill Accelerator (second Mac) | `omlx/prefill_helper/adapters/qwen4_exp.py` | `prefill_helper_node_id`, `prefill_helper_layers` | None | source-established; needs a second host, out of scope for this track |
| Vision input | `vendor/vision.py`; engine rejects audio for Qwen4 (`omlx/engine/vlm.py`) | none | text and image | source-established |
| oQ quantization (oQ4e, oQ6e) | `omlx/oq.py` (`_is_qwen4_exp_config`, streamed calibration, n-gram group size 32) | converter options "Preserve MTP weights" (adds `-mtp`) | n/a to serving | source-established; `docs/oQ_Quantization.md` documents it |
| mlx-vlm reference (no oMLX fused kernels) | `mlx_vlm/models/qwen4_moe` reuses `qwen4_exp` (`origin/main`: `qwen4_exp/language.py` 2,253 lines, one QSA kernel file `qsa_kernel.py`, `ple_storage.py`, `fp8.py`) | n/a | n/a | source-established; the oMLX vendored `language.py` is 5,387 lines and adds the HC, fused-attention, NAX and MTP verify paths |

## Source observations that could affect correctness or speed

All items are **Inferred**: read from source, not exercised. Each names a check
that would settle it.

1. **Kernels tuned on a different geometry.** The fused dense-attention rows
   (`vendor/attn_fused.py` `row_plan`) transcribe MLX's vector-SDPA plan "for 12
   query heads per KV head" with the one-pass/two-pass switch at 1024 keys.
   Qwen4-35B-A3B has 8 query heads per KV head. `ready` admits any ratio >= 6
   and even, so 8 passes the gate; whether MLX's plan at ratio 8 matches the
   transcribed one is not shown, and the row-exact MTP verify claim (bits equal
   to serial decode) rests on it. The gate also requires GPU class suffix `d`;
   this host reports `applegpu_g16s` (read with `mx.device_info()` through the
   profiler's tiny-model run, `attn_fused_rows_available` false), so the fused
   dense-attention rows do not engage here and the ratio question is moot on this
   machine.
   Check, only if a `d` class GPU is used: run `tests/test_qwen4_verify_attention_rows.py` and a bitwise
   comparison against `mx.fast.scaled_dot_product_attention` at ratio 8.
2. **Thresholds measured elsewhere.** The row thresholds in `qsa_fast.py`
   (32/8/24 rows) and the 16-token gathered crossover are commented as measured
   on M5 and M3 Ultra with the Flash-Next model, not on M4 Max or this
   checkpoint. The same applies to `_MEASURED_FAMILIES = ("qwen4_exp",)` for A8.
   They may be right here; the source does not say so.
3. **NAX-gated paths are probably dormant on M4 Max.** `qsa_nax.py`,
   `hc_prefill_nax.py`, A8 prefill, and the 8192-token wide prefill step (unless
   expert offload is on) all require NAX. The slower non-NAX paths are the ones
   this track will actually run; profile those, not the documented ones.
4. **PLE mode is not what `auto` suggests.** `resolve_ple_runtime_mode`'s `auto`
   would choose mmap for oQ6e (45.37 GiB > 70% of 64 GiB = 44.8 GiB) and resident
   for oQ4e, but the loader passes `resident` or `mmap` explicitly whenever model
   settings exist, so `auto` is bypassed. Resident-versus-SSD is decided by
   `qwen4_ple_ssd_offload` or by the engine's forced-offload rule against the
   memory ceiling. Record the effective mode in every run; do not infer it from
   the checkpoint.
5. **SpecPrefill is not wired for this architecture.** No file under
   `omlx/specprefill/` or `omlx/patches/specprefill.py` mentions Qwen4, and the
   real-model integration test lists only `qwen3_5` and `qwen3_5_moe`. A sparse
   prefill that skips tokens would also leave the 30 GDN layers' recurrent state
   and the QSA indexer keys and positions without those tokens. Treat it as
   unsupported until a correctness check says otherwise; it is a different
   mechanism from the native QSA sparsity, as the thread already notes.
6. **MTP head history across cache restores.** The prefix cache stores only the
   backbone cache; MTP priming survives a warm restore through a four-entry
   in-memory sidecar. A restore whose snapshot was evicted restarts speculative
   decoding unprimed, which would show as lower acceptance on warm turns. It
   couples cache hit rate to MTP effectiveness in any trace that mixes the two.
7. **Quantization provenance limits quality comparisons.** Both checkpoints used
   one imatrix (insufficient coverage per the report, 12 zero-count expert
   entries, 3 tensors without imatrix), and the n-gram table and experts follow
   the level's bit width while everything dense stays 8-bit. oQ4e versus oQ6e
   therefore differs in experts, n-gram table and `lm_head` only; a quality gap
   cannot be attributed to calibration.
8. **Config defaults differ between runtimes.** mlx-vlm's `qwen4_moe` `TextConfig`
   defaults to 512 experts, 10 per token, indexer head dim 256 and 512 n-gram
   shards; the oMLX vendored defaults to `hc_lowrank` 320 and other Flash-Next
   values. This checkpoint's `config.json` sets every one of them, so nothing
   changes here, but a config missing a key would load silently with the wrong
   geometry.
9. **Likely bottlenecks to profile first.** Decode reads about 3B active
   parameters of experts plus the dense groups, so the shared-expert, router,
   HC and GDN projections (8-bit, small) are launch-bound rather than
   bandwidth-bound; the code reflects this (fused HC, fused GDN decode,
   gate/up fusion). Prefill at long context is dominated by QSA gather and, if
   PLE is on SSD, row gathers per chunk. Which dominates here is a question for
   the profile, not for this inventory.
10. **Vision is resident cost for text work.** 0.83 GiB of BF16 vision weights
    sit in the checkpoint; whether the VLM engine loads them for text-only
    requests was not read.

## What this inventory does not establish

- That any path above engages on the target host, runs, or is correct there.
- Any speedup, memory figure or acceptance rate. Residency numbers above are
  the runtime's estimator applied to header sizes, not observed footprints.
- Any claim about checkpoint quality, or about oQ4e versus oQ6e beyond the byte
  and bit differences listed.
- Behaviour of other runtimes (mlx-lm, vLLM); only the oMLX and mlx-vlm sources
  named above were read.

## Next steps

Smoke-test one checkpoint with PLE mode, MTP and cache settings pinned and
logged, then read the load log for the three "not used" lines (HC fused,
fused attention, NAX) before running any matrix. Intake fields this page fills:
primary sources, architecture, precision and quantization, and the
capability matrix. Related: [Qwen4 thread](qwen4-inference-optimization.md),
[new-model playbook](../docs/new-model-optimization-playbook.md),
[EVIDENCE.md](../EVIDENCE.md).
