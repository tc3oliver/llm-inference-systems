# Dispatch map — Qwen4-35B-A3B on ROCm, gfx942 (MI300X) against gfx950 (MI355X)

**Status: source inspection only. No GPU was used and nothing here was run or
measured.** Every row in the dispatch table is **Observed (source)**: it
restates what the installed source says at the revision below, with the file
and line where the decision is made. The ranked gap list at the end is
**Inferred** throughout; each entry names the profile that would confirm or
kill it.

## Pinned inputs

| Input | Revision |
| --- | --- |
| Image `vllm/vllm-openai-rocm:qwen4` | image id `f0b1907a237b` |
| vLLM in the image | `0.35.0.dev0+g683f0b06219e.rocm100` |
| AITER in the image | `amd-aiter 0.1.29.post1` = tag `v0.1.29.post1` = `cfd296392661` |
| amd-kernels in the image | `20261204.0+g9015fa382a06` (FlyDSL staging package, gfx950) |
| FlyDSL / Triton / torch / ROCm SDK | `0.5.0` / `3.8.0+git669b31ac` / `2.13.0+rocm10.0.0` / `10.0.0` |
| vLLM `origin/main` for comparison | `c8bf9ba4c` (fetched 2026-12-07) |
| AITER `origin/main` for comparison | `080a5777e` (fetched 2026-12-07) |
| Checkpoint `Qwen/Qwen4-35B-A3B-FP8` | `4d35041f` (`config.json` only) |

Provenance of the vLLM build. `g683f0b06219e` is not reachable from vLLM
`origin/main` and is not a ref tip on the remote, so the image was built from
an unpublished branch. Comparing the image's `vllm/models/qwen4_exp/` tree
with every `main` commit that touched it, the nearest is `937ab3837`
([vllm#71659](https://github.com/vllm-project/vllm/pull/71659), "Add Qwen4
MoE"), with 21 files differing. The image carries AMD work that `main` merged
later (the `--monokernel` `specialized_decode/` package of
[vllm#71973](https://github.com/vllm-project/vllm/pull/71973)) and hooks into
`amd_kernels` that `main` does not have at all. Line numbers below are in the
image's installed `vllm` package, whose layout is the repository's
(`vllm/...`), unless a row says `main`.

## Model facts the dispatch depends on

From `config.json` through the image's config adapter
(`vllm/transformers_utils/config.py:444-455` rewrites `qwen4_moe` to
`qwen4_exp`; the resulting `Qwen4ExpTextConfig` reports `layer_types` as 30
`linear_attention` and 10 `indexed_attention`). **Observed (source).**

- 40 decoder layers: 30 Gated DeltaNet (16 K heads, 32 V heads, head dim 128,
  conv width 4) and 10 QSA layers (16 Q heads, 2 KV heads, head dim 256,
  partial rotary 0.25, interleaved MRoPE).
- QSA indexer: 4 heads, 1 KV head, head dim 128, compress ratio 4, budget 2048
  tokens (512 four-token blocks).
- MoE: 256 routed experts, top-8, intermediate 512; one shared expert,
  intermediate 512, with a sigmoid gate.
- HyperConnection: `hc_count` 4, `hc_lowrank` 256, so the multi-stream state is
  8192 wide.
- PLE n-gram embedding on layer 2 only (`ple_layer_ids [2]`, `ngram_size` 3,
  8 heads per n-gram).
- MTP: one layer, built as a QSA layer (`vllm/models/qwen4_exp/amd/mtp.py:234`).
- Quantization: FP8 block `[128, 128]`, dynamic activations. Its
  `modules_to_not_convert` (809 entries) lists every attention `q/k/v/o_proj`,
  every GDN `in_proj_*`/`out_proj`/`conv1d`, every `shared_expert.*`, every
  router `gate`, every HC weight, every `index_qk_proj`, `lm_head` and
  `embed_tokens`. **So only the routed experts are FP8; every dense projection
  and the LM head run as BF16 GEMMs.** The byte share of each tensor class is in
  [`../qwen4-compression/low-rank.md`](../qwen4-compression/low-rank.md); it is
  not restated here.

## The switch that decides most rows

`VLLM_ROCM_USE_AITER` defaults to **off** (`vllm/envs.py:1327-1329`), and the
image does not set it (its environment sets only `AITER_ROCM_ARCH`,
`PYTORCH_ROCM_ARCH` and the ROCm SDK paths). Every `rocm_aiter_ops.is_*` gate
below that starts with `cls._AITER_ENABLED` is therefore false on **both**
architectures unless the server is launched with `VLLM_ROCM_USE_AITER=1`.
Two exceptions in the image do not consult it: the QSA indexer scorer
(`_use_aiter_mqa` only checks that `aiter.ops.qsa` imports,
`vllm/models/qwen4_exp/amd/ops/qsa.py:1056-1082`) and the amd-kernels QSA
attention hooks (they check only gfx950 and FlyDSL). On `main` the scorer gate
also requires `rocm_aiter_ops.is_enabled()` (`main`:
`vllm/models/qwen4_exp/amd/ops/qsa.py:1043-1046`).

A baseline on either architecture is therefore one of two configurations, and
a run record has to say which.

amd-kernels gates everything on one function: `available()` is true only on
gfx950 with FlyDSL importable (`amd_kernels/routes.py:20-26`). Every
amd-kernels row below is gfx950-only for that reason, and the package's own
metadata calls it "FlyDSL kernels for AMD gfx950 (MI355X)".

## Dispatch table

"A=0" and "A=1" mean `VLLM_ROCM_USE_AITER` unset and set to 1. "Slower on
gfx942?" is an **Inferred** reading of the code path (a missing tuned or fused
kernel), not a measurement.

| Op | gfx950 | gfx942 | Gate (file:line) | Slower on gfx942? |
| --- | --- | --- | --- | --- |
| Model class | `qwen4_exp/amd/` package | same | `vllm/models/qwen4_exp/__init__.py:32` (`is_rocm()`) | no |
| Graph mode | torch.compile piecewise + full graphs for uniform batches; QSA, PLE short conv and GDN core are splitting ops | same | ROCm keeps Qwen4Exp out of breakable graphs `vllm/config/vllm.py:146-170`; splitting ops `vllm/config/compilation.py:977-981`; QSA, indexer and GDN builders report `UNIFORM_BATCH` (`qwen4_exp/common/qsa.py:29`, `common/qsa_indexer.py:638`, `v1/attention/backends/gdn_attn.py:226`) | no |
| QSA fused prepare (indexer Q norm+RoPE, K group compress, both side caches, main QK-norm+RoPE+gate+KV write) | Triton `qsa_prepare` | same | shapes only: `amd/ops/qsa_prepare.py:17-46` (head dim 128, rotary 64, one KV head); used when `amd/qsa.py:741-746` | no |
| Indexer cache dtype | BF16 by default; FP8 = `float8_e4m3fn` | BF16 by default; FP8 = `float8_e4m3fnuz` | `amd/qsa_indexer.py:135-147` (`indexer_kv_dtype` auto → bf16); `platforms/rocm.py:1256-1265` | see next row |
| Indexer scoring, BF16 cache | AITER `qsa_paged_mqa_logits` (Triton, stacked decode); prefill chunks above 256 rows go to AITER's FlyDSL scorer | AITER Triton stacked decode only; no FlyDSL scorer | FlyDSL scorer `get_cdna_version() != 4 → None` `amd/ops/qsa.py:948-957`, used at `:1127-1135`; AITER tile from `configs/<arch>/triton/attention/qsa/DEFAULT.json` | yes for prefill (no FlyDSL scorer). The gfx942 tile file holds the same values as gfx950's (**Inferred:** copied rather than tuned) |
| Indexer scoring, FP8 cache | AITER Triton (Q cast to BF16, unit scale plane) | **vLLM's own Triton `qsa_mqa_paged`**: AITER is skipped | `_use_aiter_mqa` accepts Q dtype `bfloat16` or `float8_e4m3fn` only `amd/ops/qsa.py:1069-1077`; same list on `main`. AITER's own FP8 dtype on gfx942 is `e4m3fnuz` (`aiter/ops/triton/attention/qsa.py:27`, `aiter/utility/dtypes.py:11`). Fallback row profile CDNA3 `(32, 32, 4)` `:23`, no FP8 upcast on CDNA3 `:875` | yes, and the gate looks like an omission on the vLLM side |
| Indexer block top-k | vLLM `ops.top_k_per_row_decode` | same | ROCm branch `amd/ops/qsa.py:1211-1221` (CUDA gets cooperative/persistent top-k `:1186-1210`). AITER ships a gfx942 `topk_per_row_decode` asm directory that this path does not call | parity |
| Index expansion | vLLM Triton `expand_qsa_block_indices_cuda` | same | `amd/ops/qsa.py:1222-1230` | no |
| QSA sparse attention, decode rows | amd-kernels `qsa_sparse_decode_paged` (FlyDSL, D256) | vLLM Triton split-K `qsa_sparse_paged_attention` | `amd/qsa.py:423-446`, blocker `:564-578`; amd-kernels refuses off gfx950 (`attention/qsa_sparse_decode_common/host.py:30`). Triton tile choice `amd/ops/qsa.py:1286-1318`: BF16 cache gets a CDNA3/4 profile; an FP8 cache falls to the shared profiles "tuned on GB300" with one warp on CDNA | yes. AITER's FlyDSL `qsa_sparse_decode` is gfx950-only too (`aiter/ops/flydsl/qsa_sparse_decode.py:84-87`) |
| QSA sparse attention, prefill rows | amd-kernels `qsa_sparse_prefill_paged` (FlyDSL) at ≥768 rows, else Triton | vLLM Triton split-K | `amd/qsa.py:411-419`, `:536-561` | yes. **AITER 0.1.29.post1 ships a gfx942-only FlyDSL QSA sparse prefill** (`aiter/ops/flydsl/qsa_sparse_prefill.py:3`, `:330`; BF16, D256, 256-1024 blocks in steps of 256, ≤16 Q heads per KV head, reads a token pool through a slot table). Qwen4's 512 blocks and 8 Q heads per KV head fall inside those limits. Neither the image nor vLLM `main` calls it (`git grep qsa_sparse_prefill origin/main -- vllm` is empty). AITER `main` adds FP8 `e4m3fnuz` K/V to it ([aiter#8149](https://github.com/ROCm/aiter/pull/8149)) |
| QSA output buffer | `output.zero_()` per call | same | `amd/qsa.py:353` | no (one memset per QSA layer on both) |
| Main KV cache dtypes | `auto`/`bfloat16`/`fp8`/`fp8_e4m3`; Octave rejected | same, **plus Octave** (`octave_k3v4`, `octave_k3v3`, `octave_k3v3_compact`) | QSA accepts these `amd/qsa.py:137-148`; FP8 cache needs unit scales `:398-405` and is viewed as `fp8_dtype()` (`e4m3fnuz` on gfx942) `:388-395`; Octave backend is CDNA3 or RDNA3 only `v1/attention/backends/rocm_octave_attn.py:48-60`, `:121-126`, head 256 / rope 64 (Qwen4's shape); QSA path `torch.ops._C.octave_decode_sparse` `amd/qsa.py:362-384` | no — Octave is a gfx942-only option. NVFP4 KV is not offered on the AMD QSA path. Q stays BF16 (`amd/qsa.py:396-397`) |
| GDN causal conv, prefill | AITER FlyDSL `causal_conv1d_prefill_flydsl_fn` (A=1) | vLLM Triton `causal_conv1d_fn` | `_flydsl_causal_conv1d_prefill` requires A=1 and CDNA4 `qwen_gdn_linear_attn.py:210-227`, used `:2379-2412` | yes with A=1 |
| GDN chunked prefill | A=1: AITER single-kernel FlyDSL `gdn_fused_prefill` (or the amd-kernels XCD-sharded copy), else AITER FlyDSL multi-kernel chunk path; A=0: FLA Triton | A=1: AITER FlyDSL multi-kernel chunk path (`aiter_flydsl`); A=0: FLA Triton | single-kernel: "Supported: gfx950" `aiter/ops/flydsl/gdn_fused_prefill.py:98`, `:143`; vLLM gate `qwen_gdn_linear_attn.py:146-208`, `:2465-2495`. Backend auto-select `on_mi3xx()` (gfx942 and gfx950) `:476-490`. AITER's `chunk_gdn_h_opt_tuned.csv` is header-only (untuned on both) | yes with A=1 (no single-kernel prefill) |
| GDN decode, no speculation | A=1: AITER fused conv+delta-rule+gated-norm `fused_gdn_decode_qkvz` (one launch); A=0: FLA chain | A=1: AITER Triton `fused_rearrange_sigmoid_gated_delta_rule` + conv update; A=0: FLA chain | fused kernel gfx950 only `_aiter_ops.py:2901-2923`; refuses when speculation is configured `qwen_gdn_linear_attn.py:1166`; AITER Triton availability `:119-131` | yes with A=1, but only for non-MTP serving |
| GDN decode, MTP verify | vLLM Triton port `fused_gdn_decode_post_conv_mtp_triton` | same | `VLLM_GDN_DECODE_KERNEL` default `cuda` (`envs.py:1289-1293`); on ROCm `supports_fused_mtp_decode()` is true and the impl is the Triton port `qwen_gdn_linear_attn.py:314-324`, `:1084-1105`; `forward_hip` then takes the generic path `:1569-1626` | parity |
| `--monokernel` (persistent FlyDSL decode/verify of GDN runs) | opt-in; TP1; MXFP4 or BF16 routed experts; ≤16 rows | refused | `amd/specialized_decode/runtime.py:88-93` ("gfx950 only"), expert formats `:242-274` (no FP8), `MAX_ROWS` `:279` | n/a for this FP8 checkpoint on either arch |
| HC combine + mix (81 sites per forward: 2 per layer + final mixer) | A=1: amd-kernels fused FlyDSL (2 kernels ≤16 tokens, 4 kernels ≤192) and AITER two-stage FlyDSL ≤2 tokens; above that the Triton chain | A=1: AITER two-stage FlyDSL ≤4 tokens; above that the Triton chain. A=0 (both): Triton chain | thresholds `amd/hyperconnection.py:329-335`; two-stage gate CDNA3 or CDNA4 `_aiter_ops.py:2990-2995`, cap 4 `:3013-3032`; amd-kernels gate CDNA4 + package `_aiter_ops.py:2997-3011`; AITER's HC kernel targets both (`aiter/ops/flydsl/kernels/hyper_connection_gated_residual/k2.py:16-17`). Triton chain: `_hc_combine_norm` → down GEMM → `_hc_silu` → up+gate+mix (`amd/ops/hc.py:389-432`) | yes, from 5 to 192 tokens with A=1 |
| RMSNorm (Gemma-style q/k/indexer norms) | `ir.ops.rms_norm`; AITER provider when A=1 and graphs on | same | `platforms/rocm.py:1448-1456`; `layers/layernorm.py:165-181` | no |
| Dense BF16 GEMM (attention qkv/o, GDN in/out proj, shared expert, router gate, HC down/up, indexer qk, LM head) | `wvSplitKrc` for 10-128 rows; `wvSplitK` ≤5 rows; `LLMM1` 1 row; A=1: AITER `tgemm` (tuned CSV incl. `qwen4_35b_a3b_bf16_tuned_gemm.csv`, gfx950 rows only); else `F.linear` | `wvSplitK` ≤5 rows; `LLMM1` 1 row; else **`F.linear` (hipBLASLt default heuristics)** at every A setting | `layers/utils.py:480-605`: `wvSplitKrc` needs `on_gfx950()` `:511-528`; AITER Triton GEMM excluded on fnuz platforms `:278-301`; `tgemm` needs `on_gfx950()` `_aiter_ops.py:2844-2847` | yes, between 6 and 128 rows, which is where MTP verify batches land |
| Routed experts, FP8 block (w8a8, 128×128) | A=1: AITER `fused_moe` (CK 2-stage / asm `fmoe_*blockscaleFp8*`); A=0: vLLM Triton `fused_moe` | same backends | AITER first in priority `layers/fused_moe/oracle/fp8.py:104-121`, explicit env handling `:515-527`; AITER needs A=1 (`experts/rocm_aiter_moe.py:520-530`). Checkpoint `e4m3fn` weights are renormalized to `e4m3fnuz` at load on gfx942 (`quantization/fp8.py:755-760`) | **tuning gap on both, wider on gfx942**: no AITER tuned `fmoe` row for (2048, 512, E256, top-8, `per_1x128`) in the image for either arch; AITER `main` has 3 gfx950 rows ([aiter#7599](https://github.com/ROCm/aiter/pull/7599)) and none for gfx942. vLLM Triton configs for E=256 FP8 block on MI300X exist only for N=256 (the TP2 shard); TP1 (N=512) has none, on `main` too |
| Router top-k (softmax, renormalize) | A=1: AITER `topk_gating`; A=0: vLLM `topk_softmax` | same | CDNA3 or CDNA4 `_aiter_ops.py:2529-2540`; `fused_moe/router/fused_topk_router.py:94-127` | no |
| Shared expert | BF16 MLP via the dense GEMM row, separate from routed experts | same | AITER shared-expert fusion off by default (`envs.py:1479-1482`); BF16 shared vs FP8 routed weights (**Inferred:** fusion would not apply to this checkpoint anyway) | via the GEMM row |
| PLE n-gram ids, gate, short conv | vLLM Triton (`common/ops/ple.py:23-540`) | same | — | no |
| PLE embedding lookup | device table (`VocabParallelEmbedding` gather); pinned host table only with engram CPU offload | same | `amd/ple_layer.py:264-272`; NVFP4 tables refused on ROCm `:262-266` | no; no per-step host-to-device copy by default |
| MTP drafter | same decoder classes as the target (QSA layer + MoE + HC) and its own LM head | same | `amd/mtp.py:50-55`, `:234`, `:420-426` | inherits every row above |
| Sampler (top-k / top-p) | vLLM Triton `apply_top_k_top_p_triton` (no FlashInfer on ROCm) | same | `v1/sample/ops/topk_topp_sampler.py:220-221` | no |

## gfx950-only code that this path reaches, and whether gfx942 has a counterpart

| gfx950-only piece | Where | gfx942 counterpart |
| --- | --- | --- |
| amd-kernels QSA sparse decode (FlyDSL, D256) | `amd/qsa.py:423-436` | none in amd-kernels; AITER's FlyDSL decode is gfx950-only too |
| amd-kernels QSA sparse prefill (FlyDSL) | `amd/qsa.py:489-532` | **AITER `qsa_sparse_prefill`, gfx942-only, unused by vLLM** |
| AITER FlyDSL QSA scorer (prefill) | `amd/ops/qsa.py:948-957` | none in this AITER |
| amd-kernels fused HC (2 / 4 kernels) | `amd/hyperconnection.py:183-210`, `:270-296` | AITER two-stage HC (≤4 tokens) only |
| AITER single-kernel GDN prefill, FlyDSL conv1d prefill | `qwen_gdn_linear_attn.py:146-227` | AITER FlyDSL multi-kernel chunk prefill (A=1) |
| AITER fused GDN decode (non-MTP) | `_aiter_ops.py:2901-2923` | AITER Triton rearrange+sigmoid GDR kernels |
| `wvSplitKrc` skinny GEMM, AITER `tgemm` with Qwen4 BF16 tuned rows | `layers/utils.py:511-528`, `:597-602` | `wvSplitK` up to 5 rows, then hipBLASLt |
| `--monokernel` | `amd/specialized_decode/runtime.py:88-93` | none |
| MXFP4 MoE / MXFP4 GEMM, `asm` FP4 GEMM | `_aiter_ops.py:2806-2811`; AITER `hsa/gfx950/f4f6gemm` etc. | not applicable to the FP8 checkpoint |

Going the other way, Octave KV (`rocm_octave_attn.py:48-60`) is the one
CDNA3-only path that Qwen4's QSA layers can reach.

## Image against vLLM `main` (gfx942-relevant differences only)

- `main` has no `amd_kernels` import anywhere. Its gfx950 QSA attention and HC
  fused paths come from AITER directly or not at all; nothing changes for gfx942.
- `main` gates the AITER QSA scorer on `VLLM_ROCM_USE_AITER` as well, so with
  A=0 on `main` the BF16 indexer also falls back to vLLM's own Triton scorer.
- `main` accepts FP16 as the model dtype on the AMD path
  ([vllm#60650](https://github.com/vllm-project/vllm/pull/60650)); the image
  requires BF16 (`amd/qsa.py:629-630`).
- [vllm#71992](https://github.com/vllm-project/vllm/pull/71992) removes Triton
  JIT during serving for GDN state gather/scatter and QSA index expansion;
  whether the image carries it was not checked.
- The `_use_aiter_mqa` dtype list (no `e4m3fnuz`) and the dense-GEMM
  dispatch for gfx942 are unchanged on `main`.

## How to confirm the dispatch at run time

Log lines the code emits once per process, which a baseline log should be
searched for:

- `amd-kernels QSA sparse decode declined: qsa_sparse_decode_paged: needs gfx950 and FlyDSL`
  and the matching `... sparse prefill declined ...` (expected on gfx942).
- `Using AITER FlyDSL two-stage HC combine_and_mix for <= 4 tokens.` (A=1 only).
- `GDN spec decode kernel: cuda` and `Not using the AITER fused GDN decode kernel: ...`.
- The fused-MoE oracle's chosen backend (`make_log_backend`, debug level), and
  vLLM's "Using default MoE config" warning when no Triton config file matches.

Kernel names in a trace separate the rest: `Cijk_*` (hipBLASLt) against
`wvSplitK*` for the dense GEMMs, `_qsa_sparse_paged_gqa_splitk_kernel` for QSA
attention, `_qsa_mqa_paged*` against AITER's `qsa` kernels for the scorer,
`fused_moe_kernel` (Triton) against `fmoe_*`/`ck2stages` (AITER).

## Suspected gfx942 gaps, ranked

All entries are **Inferred** from the dispatch above. None has been profiled,
and the ranking is a judgement about where the code differs most on the paths
a decode or prefill step spends its time in, not a measured share.
**Not established:** the absolute cost of any of these on MI300X, and whether
the gfx950 path is faster at all for these shapes on its own hardware.

### Decode (including MTP verify)

1. **Dense BF16 GEMMs above 5 rows go to hipBLASLt defaults.** Every dense
   projection and the LM head are BF16 in this checkpoint, and gfx942 gets no
   skinny kernel between 6 and 128 rows and no AITER tuned GEMM at any size.
   MTP verify multiplies rows per request, so even small concurrency leaves the
   `wvSplitK` range. Confirm: per-shape kernel time for `Cijk_*` at 1, 4, 8,
   16, 32, 64 rows against a `wvSplitK`/tuned baseline; count rows per step.
2. **Fused MoE runs untuned on gfx942.** No AITER tuned row and no vLLM Triton
   config for TP1 (N=512) on MI300X; AITER `main` tuned this exact shape for
   gfx950 only. Confirm: `fused_moe_kernel` or `fmoe_*` time per layer, A=0
   against A=1, and an AITER tuning run for (2048, 512, 256, 8, per_1x128) on
   304 CUs.
3. **HyperConnection: 81 sites a step, a 4-5 launch Triton chain each above 4
   tokens** (above 0 with A=0). gfx950 has a 2-kernel fused site up to 16
   tokens. Confirm: kernel count and summed time of `_hc_*` kernels plus the HC
   GEMMs per step; whether graph replay hides the launch gaps.
4. **QSA sparse attention decode on vLLM's Triton split-K.** gfx950 uses a
   FlyDSL D256 kernel; with an FP8 KV cache gfx942 also lands on profiles tuned
   on GB300. Confirm: `_qsa_sparse_paged_gqa_splitk_kernel` + merge time per
   QSA layer at batch 1-64, BF16 against FP8 cache.
5. **FP8 indexer cache bypasses AITER on gfx942** because the vLLM gate lists
   `e4m3fn` only while AITER's FP8 type there is `e4m3fnuz`. Scoring cost
   grows with context, so this matters at long context with
   `indexer_kv_dtype=fp8`. Confirm: scorer kernel time at 32k/128k context, BF16
   against FP8 indexer cache; then a correctness check before treating the gate
   as a bug.

### Prefill

1. **QSA sparse prefill on Triton while a gfx942 FlyDSL kernel sits unused in
   the shipped AITER.** Its documented limits cover Qwen4's shapes; it is BF16
   only in 0.1.29.post1, and FP8 `e4m3fnuz` arrives in AITER `main`. Confirm:
   QSA attention share of a long-prompt prefill, then the AITER kernel in
   isolation on the same indices (it takes packed or slot-table K/V).
2. **GDN chunked prefill and conv1d without the single-kernel FlyDSL path.**
   With A=1 gfx942 gets AITER's multi-kernel FlyDSL chunk path, whose tuning
   table is empty; with A=0 it gets FLA Triton. Confirm: GDN core time per
   layer at 8k/32k prompts, A=0 against A=1.
3. **Indexer scoring for prefill chunks without the FlyDSL scorer**, and a
   gfx942 stacked-decode tile identical to gfx950's. Confirm: `qsa` scorer time
   in prefill chunks above 256 rows.
4. **Dense BF16 GEMMs at prefill sizes** go to hipBLASLt on both architectures
   unless A=1 on gfx950 (AITER `tgemm`). Confirm: `Cijk_*` efficiency at
   prefill M against hipBLASLt offline tuning for these N/K.
5. **Fused MoE at prefill sizes** shares decode item 2's tuning gap.

Open on this list and worth a gfx942-specific look rather than a parity fix:
Octave KV is validated on gfx942 and matches Qwen4's head shape, and it is
refused on gfx950.
