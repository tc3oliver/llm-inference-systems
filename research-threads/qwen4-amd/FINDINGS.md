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

### F17. Component sensitivity on a BF16 reference: the noise floor is the model's, and experts are the costly component
- A transformers 5.26 BF16-dequantized reference (exact full-vocab KL, 22 arms, one corpus, one seed)
  against vLLM's FP8 serving gives KL 0.0159 / top-1 0.912, the same size as vLLM's own
  serving-setting shift (F15). Any 2^-9 relative perturbation of one trunk component (a BF16
  half-ulp) gives 0.014-0.016; 2^-12 and smaller vanish in BF16. So about 0.016 is this model's
  resolution limit for a single-component arm, not a vLLM artefact. **Measured**; mechanism
  **Inferred** (`data/raw/sensitivity/noise-*.jsonl`).
- Arms against that reference (control 0.014-0.016): routed experts INT4 g32 RTN 0.0336 and MXFP4
  (emulated) 0.0488 are clearly worse; GDN FP8 0.020, PLE INT4 0.0203 and the trunkA set
  0.0218-0.0222 sit 0.004-0.007 above control; QSA FP8 0.0167, shared expert 0.0173 and PLE FP8
  0.0171 cannot be told from control. Per-channel vs block FP8 differ by at most 0.0007 (not
  resolved). Fake-quant trunkA 0.0218 vs the real checkpoint in vLLM 0.0242. **Measured**; additivity
  not tested; INT4/MXFP4 are uncalibrated requantizations of FP8 values
  (`data/raw/sensitivity/`, `options.jsonl` in the `bit_alloc` format).
- Where the F15 divergence starts, in eager mode: the first differing module in 8- and 16-sequence
  calls is a hyper-connection input-mix projection (a small BF16 GEMM), at about 1e-8 relative,
  growing to about 1e-3 by layer 39. Not one MoE or attention kernel. `VLLM_BATCH_INVARIANT=1` refuses
  to start (`not supported for GDN_ATTN`). The graph-mode threshold itself is not located.
  **Observed** (`data/raw/kl/layer-divergence-eager.txt`).
- Feeds: OSS model (an expert-precision change must beat 0.034 KL to be worth its kernel; QSA and
  shared expert can drop to FP8 at no resolvable quality cost); article (a quantization claim on
  this model needs to clear about 0.016 KL first).

### F16. Two vLLM servers sharing one MI300X hung together under concurrent load
- Two `qwen4-gfx942` servers co-resident on one GPU (`gpu_memory_utilization` 0.45 each,
  `max_num_seqs` 32), both serving batched load (about 14-16 running requests each), stopped at the
  same second: GFX activity 100%, 0 tokens/s for more than 10 minutes, both engines silent; the GPU
  recovered when the containers were removed. Alternating traffic (one server loaded at a time) did
  not hang. **Observed**, n=1. Mechanism **Not established**.
- Rule adopted: timed pairs serve one arm at a time.
- Feeds: article (operational note); upstream issue only if it reproduces.

### F15. Batch composition changes Qwen4's logits on gfx942 by about the size of a quantization step
- With identical weights and kernels, changing batch or graph settings moves mean KL by about 0.015
  and top-1 agreement to 0.90-0.92 over 32,704 positions (`enforce_eager` 0.0168; `max_num_seqs` 8
  0.0148; 64 0.0163); the same settings run twice give exactly 0. In a 64-sequence call, sequences
  1-3 differ from the same prompt run alone while sequence 0 is identical. **Measured** (one seed,
  one GPU, 512-token sequences; `quality-instrument.md`, `data/raw/kl/`). Cause: **Not established**.
- Consequence: every KL comparison in this thread runs both arms at `max_num_seqs=1` with identical
  settings; arm differences under ~0.015 at other settings are not resolved.
- The dependence is deterministic per step composition: a sequence equals its alone result in calls of
  2 or 4 sequences, and differs in every row in calls of 8 or 16; repeating a call, or the same prompt
  twice within a call, gives identical values. **Observed** (`data/raw/kl/batch-threshold-diag.txt`).
  Candidate mechanisms under test: chunked-prefill boundaries, M-dependent MoE kernel configs.
- First use: trunkA (F13) against official at `max_num_seqs=1` gives mean KL 0.0242, p99 0.312, top-1
  0.896 (code 0.0074, tool_json 0.0112, prose 0.0190, wikitext 0.0595); official against itself, three
  repeats, exactly 0. **Measured** (`data/raw/kl/trunkA-vs-official.jsonl`). That is about 1.6x the
  batch-composition shift, so trunkA is not shown to be worse than a numerically perturbed official.
- Feeds: article (the noise floor a quantization claim must clear); possibly upstream (batch
  invariance on ROCm), once the cause is isolated.

### F14. The all-FP8 trunk decodes slower than the official checkpoint on MI300X (follows F13)
- Official FP8 vs trunkA, input 1024, output 256, MTP off, one GPU, arms alternated A O O A A O,
  3 reps, rep spread under 0.2%: AITER off, TPOT c=1 6.90 vs 5.72 ms (A slower by 20.5%), c=8 9.58 vs
  8.72 ms (about 10% slower). AITER on (first attempt): c=1 5.07 vs 4.61 ms, c=8 8.25 vs 8.24 ms.
  **Measured**, with one design caveat: both servers were resident on the GPU during timing; a
  one-server-per-rep rerun is pending.
- 25% fewer weight bytes per token did not become time: at M = 1-8 the block-FP8 GEMMs with dynamic
  per-token-group activation quantization cost more than the BF16 GEMMs they replace (**Inferred**,
  GEMM microbenchmark pending).
- Fails the predeclared speed gate (≥5% faster). Not a release in this form.
- Quality, same harness and GPU, one arm served at a time: GSM8K 5-shot on all 1,319, A 0.8415 vs
  official 0.8620 (−2.05 pp; 81 only-A vs 108 only-official, exact McNemar p = 0.058), which fails the
  predeclared −1.5 pp margin; tool calls (n=200) 0.865 vs 0.890, within the −3 pp margin, 0 malformed
  in both. AITER-on speed final: c=1 TPOT 5.08 vs 4.58 ms, c=8 1.012x. **Measured**
  (`data/raw/fp8-trunk/`). Which projection carries the loss: **Not established**.
- Feeds: article (bytes are not time on gfx942: a clean negative); upstream (skinny-M FP8 GEMM tuning
  for these shapes); OSS model only if a different FP8 scheme wins the microbenchmark.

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
- End to end, prototype (opt-in flag, gfx942, contexts ≤ 32K routed to AITER with a K/V gather) on
  vs off, one GPU, order off/on/on/off, 8 warm requests from 2 server starts per arm: TTFT 0.252 →
  0.220 s at 8K (1.145x), 0.993 → 0.904 s at 32K (1.099x); GSM8K-50 49/50 in both arms, same item
  wrong. **Measured** (`data/raw/qsa/e2e-prefill-proto/`). Not yet run: mixed prefill+decode batches,
  32K-128K, prefix-cache hits.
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
