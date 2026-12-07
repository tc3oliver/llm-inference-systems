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

### F13. An all-FP8 trunk loads and generates on gfx942; FP8 `lm_head` needs a runtime change (follows F3)
- Variant A quantizes 260 trunk tensors (GDN `in_proj_qkv/z`, `out_proj`; QSA `q/k/v/o`,
  `index_qk_proj`; shared expert `gate/up/down`) to the experts' own block-FP8 convention
  (`float8_e4m3fn`, `scale_inv = block amax / 448`, round-to-nearest, no calibration); `in_proj_a/b`,
  router, HC, PLE, embeddings and MTP are untouched. vLLM instantiates all 170 trunk linears as
  `TritonFp8BlockScaledMMKernel` / `Fp8LinearMethod` (official: BF16), and greedy completions are
  coherent. **Observed** (`fp8-trunk.md`, `data/raw/fp8-trunk/`).
- Per-token weight bytes at batch 1, MTP off: 5.64 GB → 4.22 GB (−25.1%); stored size 60.16 → 58.75
  GB. **Derived**. That decode time falls with it: **Not established** (matched-speed run pending).
- Variant B (+ FP8 `lm_head`, −34.2% bytes) fails to load: this vLLM's `Fp8Config` does not handle
  `ParallelLMHead` (`no module or parameter named 'lm_head.weight_scale_inv'`), and an online
  per-channel FP8 setting for `lm_head` is silently ignored. **Observed**.
- Feeds: OSS model (candidate MI300X release, gated on KL, speed and tasks in task #13); upstream
  (FP8 `lm_head` support, and the silent ignore); article.

### F12. AITER's uncalled gfx942 sparse-prefill kernel is faster than vLLM's Triton path (follows F5)
- On Qwen4 prefill shapes, AITER's FlyDSL `qsa_sparse_prefill` against vLLM's Triton
  `qsa_sparse_paged_attention`: 2048-row chunks 2.78x at 8K, 1.58x at 32K, 1.28x at 128K; full
  prompts 3.92x / 1.25x / 1.05x. Output within 1 bf16 ulp of Triton, both within 2.3e-3 of an fp32
  reference. **Measured** (matched in time, eager, synthetic selection; one MI300X;
  `data/raw/qsa/prefill-gfx942.jsonl`).
- Blocker: AITER wants contiguous BF16 K/V `[tokens, kv_heads, 256]`; vLLM's cache interleaves K|V
  per token, so a gather is needed each step. The gather costs 43-383 µs per layer and cuts the 128K
  chunk gain to 1.03x; the 8K chunk keeps 2.70x. **Measured**. A zero-copy path needs strided K/V
  or the paged-pool API of aiter#7556 on gfx942 (**Inferred**). End-to-end TTFT: **Not established**.
- Feeds: upstream (vLLM wiring for short and mid contexts; AITER stride support), article.

### F11. Routing gfx942's FP8 indexer to AITER is correct but slower at decode sizes (follows F4)
- With the one-line gate fix (accept `current_platform.fp8_dtype()`), AITER's scorer selects exactly
  the same token sets as vLLM's Triton scorer and an fp64 top-k: 246/246 rows over 18 cases (ctx
  8K/32K/128K × batch 1/8/32, synthetic); logits max |diff| 3.8e-6. **Observed** (synthetic data).
- Speed: whole selection 0.70-0.85x of Triton at batch 1-8, parity at 32×32K, 1.21x only at 32×128K;
  scorer kernel alone about 8-10 µs on AITER against 3-6 µs on Triton at small shapes.
  **Measured** (matched in time, arms rotated in one process). Both arms used AITER's top-k in place
  of vLLM's C++ top-k (gfx950-only in the stock image); a rerun with the native top-k on the overlay
  is pending. Update: the rerun with vLLM's native top-k on the overlay image gives 0.70-0.89x at
  batch 1-8, 1.03x at 32×32K, 1.21x at 32×128K, token sets still identical on 246/246 rows
  (**Measured**, `data/raw/qsa/scorer-gfx942-native-topk.jsonl`). End to end, 32K prompt, batch 1,
  one GPU, order base/patched/patched/base: TPOT 5.862 ms base vs 5.960 ms patched (+1.7% slower);
  GSM8K-50 49/50 in both arms with the same item wrong (**Measured** / **Observed**,
  `data/raw/qsa/e2e-extoverlay/`).
- So the gate "omission" of F4 is, on these numbers, the faster default for decode; a fix is worth
  proposing only with a shape threshold (**Inferred**).
- Feeds: article (a fallback that turned out faster); upstream only with a threshold.

### F10. The gfx942 overlay covers every native op this model can reach
- Of 294 native op names the image's python references, the overlay built from upstream `5aea30579`
  for gfx942 lacks only `fused_kda_chunk`/`fused_kda_prologue` (Kimi, not reachable here). Other
  names absent from both are CPU/XPU/NVIDIA-only or CUDA-guarded. **Observed** (op-registry diff,
  [`runtime/BUILD.md`](runtime/BUILD.md)).
- The stock image's `_C` lacks the six `octave_*` ops (Octave KV quantization) that its own QSA
  python calls; the overlay has them. Octave KV is the one KV option the dispatch map lists as
  CDNA3-only. Whether it runs correctly on gfx942 is **Not established**.
- Feeds: article (a day-0 image's binary and its python disagree); later, a KV-quant arm on MI300X.

### F9. Correction to F8: the benchmark_moe FP8 dtype fix is already an open PR
- [vllm#72285](https://github.com/vllm-project/vllm/pull/72285) (phambinhfin, opened
  2026-12-06, draft at the time of writing) makes the same one-line change F8 describes, validated by
  its author on gfx942 with other MoE models. F8's "No open PR fixes it" was wrong: the search
  missed it. **Observed** (PR page, checked 2026-12-07). F8's description of the bug stands.
- Consequence: the planned vLLM PR carries only the MI300X config of F7 and cites #72285 as the
  local prerequisite for tuning.

### F8. vLLM's MoE tuning script cannot tune block-FP8 on gfx942
- `benchmarks/kernels/benchmark_moe.py` hardcodes `quant_dtype = torch.float8_e4m3fn` in `run()`
  (vLLM main `978ffa43ba` and the image's copy). `use_fp8_w8a8` compares against
  `current_platform.fp8_dtype()`, which is `float8_e4m3fnuz` on gfx942, so the flag is False and every
  config fails at `assert A_scale is None`. A one-line change to the script's own `FP8_DTYPE` lets
  batch-1 tuning complete. **Observed** (reproduced on one MI300X; details to `fmoe-tune.md`).
- No open PR fixes it. How the existing gfx942 FP8 block configs on main were tuned is
  **Not established** (they may predate the hardcode).
- The image's copy also lacks the `Qwen4MoeForConditionalGeneration` config entry that vllm#72143
  added on main, and the image ships no `ray`. **Observed**.
- Feeds: upstream (one-line fix alongside the MI300X config of F7); article (the tuning tool itself
  did not run on the target arch).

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
