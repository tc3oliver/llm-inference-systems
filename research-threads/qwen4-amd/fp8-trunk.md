# FP8 trunk for Qwen4-35B-A3B on MI300X: build and smoke load

**Status: arm built and loaded, 2026-12-07. Nothing about quality or speed has been measured yet.**
This is candidate 1 from [`hf-model-survey.md`](hf-model-survey.md#ranked-release-ideas-for-mi300x). Its data is
in [`data/raw/fp8-trunk/`](data/raw/fp8-trunk/), described in [`data/README.md`](data/README.md#rawfp8-trunk).
Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).

## Result

- **Variant A** puts the main decoder trunk (GDN, QSA, indexer, shared expert) in block FP8 and leaves `lm_head`
  BF16. It loads in `vllm/vllm-openai-rocm:qwen4` on one MI300X. All 170 trunk linears of the target set are built
  as FP8 block-scaled linears, and it produces coherent completions (**Observed**).
- **Variant B** is A plus a block-FP8 `lm_head`. It does not load: "There is no module or parameter named
  'lm_head.weight_scale_inv'" (**Observed**). This vLLM's `Fp8Config` quantizes only `LinearBase` and MoE layers,
  so `ParallelLMHead` stays unquantized. Its online `lm_head` path refuses per-block FP8 and accepts only
  per-channel FP8 or int4 (`quantization/online/base.py`, **Observed in source**). Passing an online
  `fp8_per_channel` target for `lm_head` on top of A loaded, but it left `lm_head` BF16 without an error
  (**Observed**, `smoke.jsonl` row `trunkA+online-lm_head`). An FP8 `lm_head` therefore needs a runtime change in the
  fork; a checkpoint change cannot provide it.
- **Bytes (Derived, `bytes.csv`).** At batch 1 with MTP off, A reads 4.22 GB of weights per token against 5.64 GB
  for the official FP8, which is −25.1%. B would read 3.71 GB (−34.2%). Stored size drops only from 60.16 GB to
  58.75 GB for A (−1.41 GB) and to 58.24 GB for B.

## Method

`scripts/make_fp8_trunk.py` reads the official FP8 checkpoint (revision `4d35041fcd01`) and writes a new one.

**Convention, copied from the experts (Observed).** For an expert weight `[512, 2048]` stored as `float8_e4m3fn`,
the checkpoint has `weight_scale_inv` of shape `[4, 16]` in float32. Every 128×128 block of the quantized weight
has max |q| = 448.0, so `weight_scale_inv = block amax / 448` and dequant = q × `weight_scale_inv`. The script
applies the same rule to the BF16 source weights, with round-to-nearest and no calibration. The scale tensor is
named `<name>.weight_scale_inv` and placed in the same shard.

**Quantized (main decoder only):** per-layer counts in `manifest-trunkA.json`.

| Tensor | Count | Shape |
|---|---:|---|
| `linear_attn.in_proj_qkv`, `in_proj_z`, `out_proj` | 30 each | [8192,2048], [4096,2048], [2048,4096] |
| `self_attn.q_proj`, `k_proj`, `v_proj`, `o_proj` | 10 each | [8192,2048], [512,2048] ×2, [2048,4096] |
| `self_attn.indexer.index_qk_proj` | 10 | [640,2048] |
| `mlp.shared_expert.gate_proj`, `up_proj`, `down_proj` | 40 each | [512,2048] ×2, [2048,512] |
| `lm_head` (B only) | 1 | [248320,2048] |

That is 260 tensors in A and 261 in B. Seven of the 33 shards were rewritten and 26 were copied, then compared byte
for byte. A read-back check over B's rewritten shards found all 16,340 untouched tensors bit-identical to the source
(**Observed**).

**Kept BF16, by choice:**

- `in_proj_a` and `in_proj_b` are [32, 2048], about 3.9M parameters across 30 layers, or 0.27% of the quantized
  bytes. Their N is not a multiple of 128, and vLLM's `in_proj_ba` does not take block FP8.
- Also kept: router `mlp.gate`, `shared_expert_gate`, `conv1d`, every hyper-connection tensor, `embed_tokens`, the
  PLE block (FP8 table and BF16 `key/value_proj`), norms and vision.

**MTP is unchanged in both variants.** MTP does not enter the main model's next-token distribution, which is what
the KL instrument grades. Quantizing its trunk could move only draft acceptance. Keeping it fixed means a KL change
comes from the main trunk alone, and a speed change with MTP on is not confounded by a different drafter. An MTP
trunk variant is a separate arm if acceptance turns out to matter.

`config.json` changes in one place only: the quantized modules are removed from
`quantization_config.modules_to_not_convert`. A has 549 entries left and B has 548, against 809 in the source.
Everything else, including tokenizer files and remote code, is copied unchanged. The outputs live outside the
repository, in the lab data area, as `Qwen4-35B-A3B-FP8-trunk{A,B}/`.

**Weight-space error (Observed, not a quality measure).** The dequantized weight's relative RMSE against BF16 has a
median of 0.0263 and a maximum of 0.0265 (`layers.7.self_attn.k_proj`). This is uniform across tensors, as
round-to-nearest E4M3 would predict. It says nothing about KL.

## Bytes

From the official checkpoint's safetensors headers (**Observed**), the main-model components the arithmetic uses
are: routed experts 32.22 GB FP8, main trunk 3.616 GB BF16, and `lm_head` 1.017 GB BF16. The table below is
**Derived**, with assumptions: batch 1, MTP off, every trunk linear read once per token, the 8 of 256 routed experts
per layer read, and the embedding and PLE-table gathers counted as zero.

| Arm | Stored shards | Per-token weight bytes | vs official |
|---|---:|---:|---:|
| `Qwen/Qwen4-35B-A3B-FP8` | 60.157 GB | 5.640 GB | |
| A (trunk) | 58.748 GB | 4.222 GB | −25.1% |
| B (trunk + `lm_head`), does not load | 58.239 GB | 3.714 GB | −34.2% |

The quantized tensors drop from 2.836 GB to 1.419 GB in A, scales included. With `lm_head` they drop from 3.854 GB
to 1.927 GB.

**Inferred, not established:** that MI300X decode time at batch 1 falls with these bytes. With AITER off, the trunk
runs on `TritonFp8BlockScaledMMKernel`. A Triton FP8 GEMM at M=1 is not obviously faster than the BF16 GEMM it
replaces, and the decode step may be bound by launch count rather than bandwidth. Only a matched-in-time speed run
answers this.

## Load evidence

All from `data/raw/fp8-trunk/smoke.jsonl` (**Observed**). Each run took one leased GPU. The container saw only that
GPU's render node: `device.count` was 1, and the PCI bus id matched the lease.

- **vLLM's own backend table for A:** `linear | 170 | TritonFp8BlockScaledMMKernel |
  …linear_attn.{in_proj_qkvz,out_proj}, …mlp.shared_expert.{gate_up_proj,down_proj}, …self_attn.{qkv_proj,o_proj},
  …indexer…`. That is 30×2 + 40×2 + 10×2 + 10 = 170, every merged target module. The official control instead shows
  `475 | unquantized [w=bfloat16]` for the same modules.
- **Per module, read from the loaded model:** `in_proj_qkvz`, `out_proj`, `shared_expert.gate_up_proj`, `down_proj`,
  `qkv_proj`, `o_proj` and `index_qk_proj` are `Fp8LinearMethod`. Their weight dtype is `float8_e4m3fnuz`, so vLLM
  renormalized the checkpoint's `e4m3fn` for gfx942. Each carries a float32 `weight_scale_inv`, for example [96, 16]
  for the merged qkvz. `in_proj_ba`, `conv1d`, the router, `shared_expert_gate`, the HC mixers, `embed_tokens` and
  `lm_head` are unquantized BF16. The PLE table is `Qwen4ExpPLEFp8EmbeddingMethod`. Routed experts are
  `Fp8MoEMethod` on `TritonExperts`.
- **Generations:** four greedy completions with thinking off are coherent in English, code and Traditional Chinese,
  and close to the control's wording.
- **With `VLLM_ROCM_USE_AITER=1`**, an earlier run selected `AiterFp8BlockScaledMMKernel` for the same 170 linears
  before it failed for the reason in the first precondition below (**Observed**, a run log that is not kept).

**Preconditions any later run must reproduce:**

1. **The image's vLLM C extensions fail on gfx942.** Both A and the official control died in the profiling run with
   "invalid kernel file", and later with `HSA_STATUS_ERROR_MEMORY_FAULT`, until the baseline harness's gfx942
   rebuild of `_C`, `_C_stable_libtorch`, `_moe_C_stable_libtorch` and `_rocm_C` was mounted over them. This agrees
   with the QSA notes in [`data/README.md`](data/README.md), which say the image's vLLM C++ extensions carry gfx950
   code only. Setting `max_num_batched_tokens` to 2048 and moving the PLE table from pinned host memory to the GPU
   did not help without the rebuild.
2. **Smoke settings:** TP 1, `max_model_len` 8192, `max_num_batched_tokens` 2048, CUDA graphs on, multimodal off,
   `engram_config.cpu_offload=False` (PLE table on GPU), and `VLLM_ROCM_USE_AITER` unset (vLLM's default is off).
   A speed comparison must fix the AITER setting identically for both arms, and should run both settings, because
   the kernel changes from Triton to AITER.

## Open

- **KL against BF16** for A and for the official FP8 at matched positions, through the kl-instrument's `tools/quant_kl`
  vLLM backend. The arm counts only if its mean KL stays near the official FP8's. The rule must be predeclared before
  the run. Mac evidence warns that GDN is sensitive at 4–5 bits (`../qwen4-compression/gdn-bits.md`); 8-bit is
  untested.
- **Speed** with the baseline harness: A against the official FP8, matched in time on the same GPU and image, at batch
  1/8/64, MTP off and on, with AITER off and on.
- **B** needs a runtime change in the fork (`Fp8Config` covering `ParallelLMHead`, or a working online per-channel
  `lm_head` target on a pre-quantized checkpoint). The silent no-op of the `targets` override is worth reporting
  upstream once it has been reproduced on its own.
- **Task scores** (tool calling, GSM8K) come only after KL passes.
