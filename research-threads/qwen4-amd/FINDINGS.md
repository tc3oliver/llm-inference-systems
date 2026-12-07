# Qwen4-35B-A3B on MI300X (gfx942): findings log

A running log, newest first. Each entry is one finding with its evidence label
([`EVIDENCE.md`](../../EVIDENCE.md)), the file that supports it, and what it could feed:
an **article** (meowcoder.com/study), an **OSS model** (Hugging Face `tc3oliver`), or an
**upstream** contribution. A finding moves here only once its source file exists; a number
appears here only after it appears in `data/`. Entries are not edited to read better later:
a correction is a new entry that names the one it corrects.

Labels: **Observed** (runtime, binary or upstream page reported it), **Measured** (matched
pair), **Derived** (arithmetic), **Inferred** (consistent mechanism, not isolated),
**Not established**.

## 2026-12-07

### F7. vLLM's default MoE path on MI300X runs an untuned Triton config for this shape
- With `VLLM_ROCM_USE_AITER` unset, the startup log selects `TritonExperts` (FP8 fnuz) and
  warns that `E=256,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json`
  is missing; Triton falls back to its default config. **Observed** (startup log).
- No MI300X file for N=512 or N=128 exists on vLLM main, and none is in flight; the N=256 MI300X
  file was tuned for DeepSeek-V3 (hidden 7168) and is the one Qwen4 at TP2 would pick, because the
  filename carries no hidden size. **Observed** ([`upstream-survey.md`](upstream-survey.md)).
- The same shape is shared by Qwen3.5/3.6-35B-A3B. Gain on MI300X: **Not established**, A/B pending
  in `fmoe-tune.md`.
- Feeds: upstream (vLLM config PR, precedent vllm#72143 for gfx1151); article (a missing JSON file
  as a default-path tax).

### F6. With AITER on, the MoE switches backend, and gfx942 has no tuned AITER rows for this shape
- `VLLM_ROCM_USE_AITER=1` selects `AiterFp8BlockExperts` (**Observed**, startup log). AITER main has
  no `gfx942,304` row for E256/top-8/I512 in any dtype; #9326 adds only the FP8 prefill tier.
  **Observed** ([`gap-feasibility.md`](gap-feasibility.md)).
- The AITER flag is off by default and the image does not set it, so "Qwen4 on MI300X" means two
  different MoE stacks depending on one environment variable. **Observed** ([`dispatch-map.md`](dispatch-map.md)).
- One ASM candidate (`fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3`) faults the
  tuner on gfx942; it maps to known upstream issues (aiter#8408 harness, #8779/#7750 wrong output on
  gfx942, #8894). **Observed**. Emsort rows are excluded from any tuned table here.
- Feeds: upstream (AITER tuned rows), article.

### F5. AITER ships a gfx942-only QSA sparse-prefill kernel that nothing calls
- `aiter/ops/flydsl/qsa_sparse_prefill.py` in AITER 0.1.29.post1 is gfx942-only and its documented
  limits cover Qwen4's shapes; neither the image nor vLLM main dispatches to it. **Observed** (source
  read, [`dispatch-map.md`](dispatch-map.md)). Speedup: **Not established** (microbenchmark in
  `qsa-gfx942.md`).
- Feeds: upstream (vLLM dispatch PR), article.

### F4. vLLM's FP8 indexer check rejects gfx942's FP8 type and falls back to Triton
- `amd/ops/qsa.py` accepts only `float8_e4m3fn` for the AITER indexer path; gfx942 uses
  `float8_e4m3fnuz`, so the indexer runs vLLM's Triton scorer instead. **Observed** (source read).
  That this is an omission rather than a deliberate guard is **Inferred**; correctness and latency of
  the AITER path on gfx942 are pending in `qsa-gfx942.md`.
- Feeds: upstream (small vLLM fix), article.

### F3. The official FP8 checkpoint quantizes only the routed experts and the n-gram table
- `quantization_config.modules_to_not_convert` lists every GDN and attention projection, the shared
  expert, HC, router and `lm_head`: the whole per-token trunk stays BF16. **Observed** (checkpoint
  config). At batch 1 the BF16 trunk is about 82% of per-token weight bytes. **Derived**
  ([`hf-model-survey.md`](hf-model-survey.md)); that decode time follows those bytes on MI300X is
  **Not established**.
- On gfx942 the small-batch BF16 GEMM fast path (`wvSplitK`) covers only up to 5 rows; MTP verify
  batches of 6-128 rows go to hipBLASLt defaults, where gfx950 has a second kernel and Qwen4-tuned
  GEMMs. **Observed** (source read, [`dispatch-map.md`](dispatch-map.md)).
- Feeds: OSS model (an all-FP8-trunk build for MI300X, `fp8-trunk.md`, KL and speed pending);
  article.

### F2. Nobody has published a Qwen4 build targeted at MI300X
- Of 500 Hub results for "Qwen4-35B", none mentions gfx942, MI300X or MI325X. AMD's
  `amd/…-Quark-MXFP4` targets MI350/MI355 (MXFP4 W4A4 has no gfx942 kernel). The vLLM Qwen4 recipe
  lists only MI350X/MI355X. **Observed** ([`hf-model-survey.md`](hf-model-survey.md),
  [`upstream-survey.md`](upstream-survey.md)).
- Feeds: OSS model (first MI300X-targeted build, if it beats the official FP8 on speed at matched
  quality); article.

### F1. The `qwen4` ROCm image cannot run on MI300X as shipped
- Its vLLM native extensions (`_C`, `_C_stable_libtorch`, `_moe_C_stable_libtorch`, `_rocm_C`) carry
  gfx950 code objects only; `clang-offload-bundler --list` shows no gfx942 bundle, and the first
  native op on MI300X fails with `hipErrorInvalidImage`. Torch, Triton and AITER JIT kernels run.
  The image's provenance file states `gpu_arch: gfx950`. **Observed**.
- Workaround: the native extensions rebuilt from upstream vLLM `5aea30579` csrc (the image's base
  commit) for `gfx942;gfx950`, overlaid in [`runtime/Dockerfile.gfx942`](runtime/Dockerfile.gfx942).
  This is a deviation: the image's own vLLM fork is not public, so its csrc is not the one built.
  Every gfx942 run in this thread uses that overlay and says so.
- Feeds: article (day-0 images are arch-specific even when every GPU is visible); upstream
  (possibly an issue on the image's arch list, owner's decision).
