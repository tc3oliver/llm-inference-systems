# Research thread: Qwen4-35B-A3B checkpoints for AMD Instinct MI300X (gfx942, vLLM ROCm)

**Status: desk survey, checked 2026-12-07. Nothing on this page was measured here, and no GPU was used.**
It extends two earlier surveys and does not repeat them: the Mac/MLX market and the model's component sizes are in
[`../qwen4-mac-hf-release-survey.md`](../qwen4-mac-hf-release-survey.md), and compression methods and papers are in
[`../qwen4-compression/survey.md`](../qwen4-compression/survey.md). What already failed on Qwen4 is listed in
[`../../docs/optimization-recipes.md`](../../docs/optimization-recipes.md). This page is about one question: what
release for **MI300X under vLLM ROCm** is missing, and which kernel would make it fast.

Labels follow [`EVIDENCE.md`](../../EVIDENCE.md), plus three more:

- **Observed**: read from a published artifact. That means the Hugging Face API, a `config.json` or safetensors
  metadata, vLLM source inside the public image `vllm/vllm-openai-rocm:qwen4`
  (digest `sha256:f0b1907a237b…`, created 2026-12-04), or a GitHub PR or issue page.
- **Publisher claim**: a number or statement a model card or PR author makes about their own artifact. It is not
  evidence about MI300X.
- **UNVERIFIED**: seen only in a search-engine summary because the primary page did not load from here
  (recipes.vllm.ai and vllm.ai timed out). It is kept so nobody searches for it again, and it is not quoted anywhere else.

Hub repositories were still changing revision on the survey date. Re-read a repository before quoting its row.

## Summary for line B

1. **Nobody targets MI300X.** All 500 hub results for "Qwen4-35B" were listed. The AMD-specific ones target
   MI350/MI355 (`amd/…-Quark-MXFP4`), Radeon/RDNA4 (NeuralNotwerk, Paiton), Strix Halo (ROCmFPx GGUF, FlagOS W8A8) or
   ONNX HIP-EP. None names gfx942, MI300X or MI325X (**Observed**). vLLM's day-0 material names MI350X/MI355X only
   (**UNVERIFIED**).
2. **Memory does not bind on MI300X, but bytes per token do.** BF16 (113.7 GB) and FP8 (60.2 GB) both fit at TP1 on
   192 GB (**Derived**). So a release earns its place through decode bytes and kernel path. Packing more replicas per
   node is a secondary reason.
3. **The official FP8 quantizes only the gathers and the experts.** It leaves the per-token trunk (GDN, QSA
   attention, shared expert, `lm_head`, HC) in BF16. At batch 1 that trunk is about 4/5 of the weight bytes read per
   token (**Derived**, below).
4. **On gfx942 the fast 4-bit MoE kernel and the published 4-bit checkpoints do not meet.** AITER's MXFP4 W4A4 MoE is
   gfx950-only. gfx942 has AITER Triton a16w4 for MXFP4 weights, and an a16wi4 int4 path that is reached only through
   online requantization (**Observed** in source and PRs). Compressed-tensors W4A16 checkpoints fall back to Triton
   WNA16 (**Publisher claim**: about 113 µs per MoE layer at one token, vllm#72085, open at the time of writing).

## Model facts that matter for gfx942

The component sizes are in the Mac survey. Two facts are added from the official FP8 repository (revision
`4d35041fcd01`), whose `quantization_config` is `fp8`, `weight_block_size [128,128]`, dynamic activations, with 809
`modules_to_not_convert` (**Observed**):

- **What is FP8:** routed experts (32.212B), the PLE n-gram table (20.480B) and the MTP layer's routed experts
  (about 0.805B), 53.498B `F8_E4M3` in total. **Derived:** 32.212 + 20.480 = 52.692, and the remaining 0.806B matches
  256 × 3 × 512 × 2048 = 0.805B.
- **What stays BF16 (3.325B):** every GDN projection (`in_proj_qkv/z/a/b`, `out_proj`, `conv1d`), every QSA
  `q/k/v/o` and indexer projection, the shared expert and its gate, the router, the hyper-connection mixers, the PLE
  `key/value_proj`, `embed_tokens`, `lm_head`, MTP non-expert weights, and the vision tower.

**Per-token weight bytes at batch 1, MTP off (Derived).** The routed experts read are 32.212B × 8/256 ≈ 1.01B
parameters. The trunk read is ≈ 2.3B (GDN 1.012, QSA 0.286, HC 0.343, shared expert 0.126, `lm_head` 0.509, router
0.021; the breakdown is from the compression survey). In the official FP8 that is about 1.0 GB of experts against
about 4.6 GB of BF16 trunk, so the trunk is about 82% of the bytes. A full-FP8 trunk would cut a token's weight bytes
from about 5.6 GB to about 3.3 GB. **Inferred, not established:** that MI300X decode time at batch 1 follows bytes.
On gfx950, AMD wrote a persistent "monokernel" for this model's decode (below), which suggests that launch count
binds at small batch.

**At high batch the experts dominate (Derived).** Once a step touches most of the 256 experts in each layer, the
step reads close to all 32.2B expert parameters: about 32 GB in FP8 against about 16 GB at 4 bits. So 4-bit experts
matter for throughput serving and FP8 trunk matters for latency.

**Two sizes in vLLM's day-0 post are explained by subtracting the table.** The post's "FP8 about 39.7 GB, BF16
72.7 GB" (**UNVERIFIED**) equal 60.20 − 20.48 and 113.68 − 40.96 (**Derived**). They are sizes without the n-gram
table, not download sizes.

## What is published for vLLM (non-GGUF, non-MLX)

Sizes are the sum of repository files, taken from the HF API. Formats come from `config.json`. Downloads and likes are
as of the survey date. Everything in the table is **Observed** unless it is marked as a claim.

| Repository | Size | Routed experts | PLE table | Trunk | MTP | Vision | Target / runtime stated | Quality published |
|---|---:|---|---|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` (BF16, 103K dl, 5.9K likes) | 113.68 GB | BF16 | BF16 | BF16 | yes | yes | vLLM, SGLang, TokenSpeed | Qwen benchmark chart |
| `Qwen/Qwen4-35B-A3B-FP8` (63K dl) | 60.20 GB | FP8 block 128 | FP8 | BF16 | FP8 experts | BF16 | same | none of its own |
| `amd/Qwen4-35B-A3B-Quark-MXFP4` (85 dl) | 66.38 GB | MXFP4 W4A4 (dynamic MXFP4 activations), Quark 0.15 | **BF16** (`*.ple.*` excluded) | BF16 | BF16 | BF16 | **MI350/MI355**, `vllm/vllm-openai-rocm:qwen4`, `VLLM_ROCM_USE_AITER=1` | Publisher claim: GSM8K 97.07 → 96.82, GPQA-D 86.55 → 86.05, AIME26 94.79 → 93.33, MMMU-Pro 76.73 → 75.35, AA-LCR 80.69 → 79.88, IFBench 53.07 → 53.87 (EvalScope) |
| `kutup-project/…-Quark-MXFP4` | 66.19 GB | same Quark MXFP4 | BF16 | BF16 | | yes | not stated | none |
| `amd/…-fp16-ve-fp16-int4-rtn-gs32` | 42.05 GB | INT4 RTN g32 (QMoE) | FP8 E4M3 | INT4 g32 incl. `lm_head` | not stated | FP16 | ONNX Runtime GenAI, HIP EP | none |
| `intel-ai/…-MXFP4-AutoRound` | 46.54 GB | MXFP4 | FP8 | BF16 | yes | yes | compressed-tensors | none read |
| `intel-ai/…-MXFP8-AutoRound` | 61.87 GB | MXFP8 W8A8 g32 | MXFP8 | partly MXFP8 | yes | yes | compressed-tensors | none read |
| `RadixArk/…-NVFP4` (16K dl, 178 likes) | 46.92 GB | NVFP4 W4A4 | FP8 | BF16 | yes | yes | ModelOpt (NEXTN spec decoding per card) | Publisher claim: GSM8K 200-subset 98.5% vs 99.0% |
| `Tech2wild/…-W4A16-FP8PLE` (2.2K dl) | 45.76 GB | INT4 g32 sym (mse), incl. MTP experts | FP8 | BF16 | yes | yes | 2× RTX 3090, vLLM `qwen4` image + 2-file patch | Publisher claim: NLL 0.987 vs 0.979 on 885 tokens |
| `ultimaterex/…-W4A16-AutoRound` | 42.32 GB | INT4 g128, MTP experts g32 | FP8 | INT4 (Linear) | yes | yes | vLLM + MTP patch | PPL table |
| `palmfuture/…-GPTQ-Int4` | 66.21 GB | GPTQ INT4 g128 | BF16 | BF16 | BF16 | yes | GPTQModel | none read |
| `JRamirez-UAB/…-GPTQ-W4A16-g64-MTP` | 64.46 GB | INT4 g64 | BF16 | INT8 channel | yes | yes | vLLM, 32–48 GB cards | |
| `Brian6145/…-AWQ-INT4` | 45.79 GB | INT4 g32 asym | FP8 | INT4 | yes | yes | GB10 | Publisher claim: n=50 subsets only |
| `kirillbilchenko/…-MXFP4-FP8Attn-FP8PLE-MxWave` | 44.50 GB | MXFP4 W4A16 | FP8 | **FP8 GDN qkv/z/out + QSA** | BF16 | yes | DGX Spark (GB10), stock `vllm-openai:qwen4` | Publisher claim: GSM8K 95.3%, 1.06 points below Qwen's FP8 |
| `primitive-ai/…-mixed-NVFP4-FP8` | 54.02 GB | NVFP4 in layers 0–9 and 30–39, FP8 in layers 10–29 | FP8 | BF16 | | yes | vLLM | |
| `Beling86/…-W8A8-INT8` | 83.92 GB | INT8 W8A8 channel/token (36 of 40 layers) | BF16 | BF16 | | yes | compressed-tensors | |
| `FlagRelease/…-W8A8-amd-FlagOS` | 80.23 GB | INT8 W8A8 | BF16 | INT8 GDN + shared | | yes | **Ryzen AI Max+ 395 (gfx1151)**, FlagOS vLLM 0.32 fork | Publisher claim: 42.5 tok/s decode at 4K–1K, bs 1 |
| `halofx/…-INT8-W8A16-GPTQ` | 80.58 GB | INT8 g128 | BF16 | INT8 | | yes | | |
| `llm-net/…-ConvRot-INT8` | 79.35 GB | Hadamard-256 rotated INT8 W8A8, incl. MTP | BF16 | partly | yes | yes | own Transformers runtime only (`trust_remote_code`) | Publisher claim: mean KL 0.012388 nats vs BF16 |
| `NeuralNotwerk/…-MXFP4-W4A8` | 64.29 GB | MXFP4 W4A8 (FP8 token activations) | BF16 | MXFP4 partly | BF16 | yes | **Radeon AI PRO R9700 (gfx1201)** + plugin; "upstream vLLM … emulates" | none: "Not formally evaluated" |
| `EliovpAI/…-W4A8-Paiton-RDNA4` | 44.60 GB | W4A8 (Paiton format) | | | separate | | RDNA4, Paiton vLLM plugin only | Publisher claim: KL 0.0347 (top-64 bound) |

Not tabulated: about 100 NVFP4 builds (Blackwell), the GGUF market (255 of the 500 results; Unsloth GGUF has 11.2M
downloads), and the MLX market (86 results, in the Mac survey). Also left out are ROCmFPx GGUFs for Strix Halo, which
use custom GGUF types that stock llama.cpp does not load (Publisher claim: mean KLD 0.0707 at 4.706 bpw against
0.0798 for MXFP4), and abliterated or uncensored fine-tunes, which change the weights and are not quantization
references.

What the table says, **Observed** unless labelled:

- **No release names gfx942, MI300X or MI325X.** AMD's own MXFP4 card lists "AMD MI350 / MI355". The only AMD
  Instinct-relevant FP8 checkpoint is Qwen's.
- **The PLE table is FP8 or BF16 in every vLLM build.** No build ships a 4-bit table. AMD's MXFP4 keeps it at BF16
  (40.96 GB), which is why it is larger (66.4 GB) than the official FP8 (60.2 GB). On the AMD path, vLLM rejects
  NVFP4 tables (below).
- **The trunk is BF16 in every major release.** Only community builds touch it: FP8 GDN/QSA (MxWave), INT8
  (JRamirez, FlagOS) and INT4 (ultimaterex, Brian6145, AMD ONNX). None of these runs on Instinct.
- **MTP is kept by every vLLM-targeted build read**, at BF16, FP8 or INT4. Vision is kept by every build except the
  RDNA4 Paiton one, which is text-only per its tags.
- **AMD Instinct quality evidence exists for one checkpoint**: AMD's MXFP4 task table, measured on MI350/MI355.
  Nobody publishes KL or task numbers for any format on MI300X.

## vLLM ROCm on gfx942: which kernels engage

Everything in this section is **Observed** in the `qwen4` image source or the cited PRs. None of it was exercised
here, so whether a path engages at runtime is **Not established** until a kernel probe confirms it (release gate 7 of
the recipes doc).

| Format | gfx942 path | Notes |
|---|---|---|
| FP8 block-128 W8A8 MoE (official FP8) | AITER fused MoE (`kFp8Static128BlockSym`, `kFp8Dynamic128Sym`), Triton fallback | MI300X uses FP8 `e4m3fnuz`; the checkpoint is `e4m3fn`. The generic FP8 path normalizes at load. |
| FP8 per-channel weight / per-token activation MoE | AITER (`kFp8StaticChannelSym`, `kFp8DynamicTokenSym`) | the PTPC-style scheme; no Qwen4 checkpoint uses it |
| MXFP4 W4A4 MoE (AMD Quark) | AITER CK `AITER_MXFP4_MXFP4` is **gfx950-only** (`rocm_aiter_moe.py`) | on gfx942 the oracle falls back to a BF16-activation backend or to `EMULATION`. Which one Qwen4 gets is Not established. A similar model failed to start on gfx942 until vllm#64084 (open, Muse Spark only), which runs Quark MXFP4 on AITER Triton W4A16. |
| MXFP4 W4A16 MoE | `AITER_TRITON_MXFP4_BF16` (`moe_gemm_a16w4`), enabled for gfx942/gfx950/gfx1250 | vllm#63522 (open) aligns its intermediate size on gfx942 |
| INT4 group-32 W4A16 MoE (compressed-tensors) | `int_wna16` oracle → Triton WNA16 (Marlin is CUDA-only) | vllm#72085 (open, draft) adds an MFMA kernel for exactly this case. Its motivation states that Triton WNA16 "dominate[s] the decode step for small-expert models such as the 35B-A3B family … about 113 us per MoE layer at one token" (Publisher claim) |
| Online INT4 g32 requant of FP8/MXFP4 experts | vllm#68150 (merged 2026-11-17): `--quantization-config.moe.weight int4_per_group_32` → AITER FlyDSL a16wi4 on gfx942 | The `qwen4` image has the config key, but its `int_wna16` oracle has no AITER backend. Whether this flag engages a16wi4 for Qwen4 in this image is Not established. |
| FP8 → MXFP4 requant (`VLLM_FP8_MOE_REQUANT=mxfp4`) | the vLLM recipe uses it on MI350X/MI355X (**UNVERIFIED**) | MXFP4 kernels need gfx950. Combining it with `int4_per_group_32` is an error (vllm#68150). |
| PLE table | AMD path accepts BF16 or FP8 (`float8_e4m3fn`) and raises on NVFP4: "NVFP4 Qwen4Exp PLE tables are not supported on ROCm yet" (`amd/ple_layer.py`); offers `cpu_offload` (pinned host, UVA), but `disk_offload` exists only in the NVIDIA path | a 4-bit NF4 table for the AMD path is a draft (vllm#60670, open). FP8 PLE on the AMD path is also tracked as vllm#55040 (open), although the image's code already accepts it. Whether an `e4m3fn` table gathers correctly on gfx942 (fnuz hardware) is Not established. |
| Decode monokernel (`--monokernel`) | refuses anything but gfx950 (`"gfx950 only"`), and expert formats `mxfp4` or `bf16` only | so MI300X runs the stock compiled forward. A gfx942 specialized decode exists for Kimi-K3 (vllm#60997, open) but not for Qwen4. |
| QSA FP8 KV cache | vllm#69266 (open): FP8 MFMA sparse attention on gfx942/gfx950 | Publisher claim: +2.6% output throughput on MI325X for the predecessor model |
| HC combine on gfx942 | vllm#59442 (merged): AITER FlyDSL two-stage kernel | |

The image ships `amd-quark 0.12.post1`, `amd-aiter 0.1.29.post1`, `flydsl 0.5.0` and Triton 3.8 (**Observed**,
`pip list`). The AMD card used Quark 0.15. Whether the image's Quark loader reads a 0.15 export is Not established.

## AMD official material

- **Instinct:** no AMD Instinct article for Qwen4 was found. AMD's day-0 posts for Qwen3.5, 3.6 and 3.8 covered
  MI300X through MI355X; the Qwen4 one has not appeared. vLLM's day-0 post lists "AMD MI350X and MI355X" and credits
  AITER and FlyDSL (**UNVERIFIED**, page did not load).
- **Client:** an AMD blog (2026-12-04) targets Ryzen AI Max and Radeon (Publisher claim, **UNVERIFIED** in detail:
  92 tok/s on Ryzen AI Max+ PRO 395, 191 tok/s on one Radeon AI PRO R9700, "preliminary").
- **Recommended formats (Inferred from the cards and code above):** MXFP4 (Quark) on MI350/MI355, and FP8 on
  MI300X by default because nothing else targets it. ROCm documentation states that MXFP4 is supported only on
  MI350/MI355 (**UNVERIFIED**).

## 2026 methods not in the compression survey

Only methods that apply to an MoE plus linear-attention hybrid are listed. Those already in the compression survey
are omitted: Minima GDN 4-bit, AlphaQ, GEMQ, MODE, BitsMoE, MxMoE, MoEQuant/EAQuant, QTIP, DWQ, KIVI, TurboQuant,
Quamba2.

| Method | Claim (author's) | Relevance on MI300X |
|---|---|---|
| **LeapQuant** ([2609.38166](https://arxiv.org/pdf/2609.38166); vLLM RFC vllm#64725, open) | INT8 GDN/KDA recurrent state, about 1.19 B/elem vs 4, requantized every 16 tokens; "average over 12 model–task pairs at 8 bits equals FP32 (75.5 vs 75.5)"; BF16 state cost Qwen3.8 "GPQA 1.7 points" (RFC) | A runtime option, not a checkpoint. The GDN state is fixed per request, so it matters at high concurrency. It needs the ReplaySSM path. |
| **NF4 PLE table** (vllm#60670 draft) | 16 Lloyd-Max levels plus an FP16 row scale, 84 B per 160-wide row; relative squared error 0.81% vs 1.04% for uniform int4 "on the real table" (of the predecessor model) | The only 4-bit table route on ROCm. Qwen4's rows are 128-wide, so the layout would need checking. It saves memory, not speed, on 192 GB. |
| **CodeQuant** ([2604.10496](https://arxiv.org/html/2604.10496), ICLR 2026) | MoE PTQ with learnable rotation plus weight-outlier clustering | Clustered weights need a LUT kernel; vLLM has a `lut_b_moe` path (CUDA-alike). It was not checked on gfx942. |
| **MR-GPTQ** ([2509.23202](https://arxiv.org/pdf/2509.23202), ICLR 2026) | block-Hadamard plus format-aware GPTQ for MXFP4/NVFP4 | It applies if MXFP4 W4A16 experts become the gfx942 format. The rotation must be folded into the weights, because gfx942 has no online-rotation MoE kernel (Inferred). |
| **ConvRot** ([2512.03673](https://arxiv.org/abs/2512.03673)) | group-wise regular-Hadamard W4A4 for diffusion transformers | The `llm-net` INT8 build applies it to Qwen4 and claims KL 0.0124 (Publisher claim), but in a Python reference runtime only |

## Ranked release ideas for MI300X

Each idea must clear the rules in the recipes doc. The arm and the reading rule are predeclared. The arm is compared
with a control of the same size and kind, matched in time on the same image and GPU. Quality is mean KL and top-1
against BF16, measured with the existing `tools/quant_kl` procedure ported to vLLM logprobs, plus task scores.
Kernel engagement is proven with a probe, not by reading source.

1. **"FP8-everything" for gfx942: official FP8 experts and table, plus FP8 GDN/QSA/shared/`lm_head` (per-channel
   weight, per-token activation).**
   *Gap:* every Instinct-relevant release leaves the roughly 4/5 of per-token bytes that sit in the trunk at BF16
   (Derived). The only FP8-trunk build (MxWave) is MXFP4 and was tested on GB10.
   *Kernel:* hipBLASLt or AITER FP8 GEMM for the linears, and the unchanged AITER FP8 block MoE. The GDN
   projections must stay in the fused path that vLLM's GDN uses; check this before building.
   *Control:* `Qwen/Qwen4-35B-A3B-FP8`, decode at batch 1/8/64 with MTP off and on.
   *Risk:* Qwen chose to keep GDN in BF16. On the Mac, GDN at 4–5 bits cost 1.22–1.58× KL (`gdn-bits`). 8-bit is
   untested here.
2. **Calibrated INT4 g32 experts (GPTQ or AutoRound, symmetric, BF16 scales, no zero points) with FP8 table and
   trunk, laid out for the gfx942 int4 MoE kernels.**
   *Gap:* no Instinct-targeted 4-bit build exists. On gfx942 the existing W4A16 builds run Triton WNA16.
   *Kernel:* AITER FlyDSL a16wi4 (vllm#68150) or the CDNA MFMA kernel (vllm#72085, open). As of the survey date,
   neither takes a calibrated checkpoint. Making one do so is a runtime change and belongs in the runtime fork, not
   in this repository.
   *Control:* the **online RTN** `int4_per_group_32` requant of the official FP8 on the same kernel, which has the
   same bytes and the same speed. A calibrated release counts only if it beats this on KL and tasks. A second control
   is the official FP8, for speed at high batch.
3. **MXFP4 W4A16 experts that load on gfx942, with FP8 table (about 46 GB vs AMD's 66 GB).**
   *Gap:* AMD's MXFP4 targets MI350/MI355, keeps a BF16 table and declares W4A4. On gfx942 it falls back
   (Inferred), and nobody reports whether it loads there.
   *Kernel:* AITER Triton a16w4. The checkpoint would be read by gfx950 natively too.
   *Control:* AMD's own MXFP4 checkpoint on MI300X if it starts, otherwise idea 2's checkpoint at matched bytes.
   *First step:* a cheap check of whether `amd/Qwen4-35B-A3B-Quark-MXFP4` starts on gfx942, and which backend the log
   names.
4. **FP8 KV-cache scales and an MTP-acceptance-tuned release (`kv_cache_scheme` in the config).** This is low
   priority. The runtime pieces are open PRs (vllm#69266), and KV is small for this model (20.5 KB per token BF16,
   per the Mac survey). Its value is concurrency at long context, not latency.
5. **A 4-bit PLE table** is deferred. It saves 10 GB of memory that MI300X does not need, and the ROCm loader for
   it is a draft PR (vllm#60670).

**Not established by anything on this page:** that any idea above is faster or better than its control on MI300X;
that the official FP8 or the AMD MXFP4 checkpoint loads and engages AITER on gfx942 in the `qwen4` image; and that
decode at batch 1 on MI300X is bandwidth-bound rather than launch-bound.

## Sources

- Hugging Face API (`/api/models?search=…`, `/api/models/<id>?blobs=true`) and each repository's `config.json` and
  `README.md`, read 2026-12-07. Key revisions: `Qwen/Qwen4-35B-A3B` `849378c8db0d`, `Qwen/Qwen4-35B-A3B-FP8`
  `4d35041fcd01`, `amd/Qwen4-35B-A3B-Quark-MXFP4` `3a6923b99623`, `intel-ai/…-MXFP4-AutoRound` `2b13f6a07b7a`,
  `Tech2wild/…-W4A16-FP8PLE` `ee8dacf40c7a`, `kirillbilchenko/…-MxWave` `63bd878fce33`.
- vLLM source in `vllm/vllm-openai-rocm:qwen4` (digest above): `models/qwen4_exp/amd/{ple_layer.py,
  specialized_decode/runtime.py, specialized_decode/mono/config.py}`,
  `models/qwen4_exp/common/ngram_embedding.py`, `model_executor/layers/fused_moe/{oracle/mxfp4.py,
  oracle/int_wna16.py, oracle/fp8.py, experts/rocm_aiter_moe.py, experts/aiter_mxfp4_w4a16_moe.py}`,
  `platforms/rocm.py` (`supported_quantization`).
- vLLM PRs and issues: [#71659](https://github.com/vllm-project/vllm/pull/71659) (Qwen4 MoE, merged 2026-12-04),
  [#68150](https://github.com/vllm-project/vllm/pull/68150), [#72085](https://github.com/vllm-project/vllm/pull/72085),
  [#64084](https://github.com/vllm-project/vllm/pull/64084), [#63522](https://github.com/vllm-project/vllm/pull/63522),
  [#60670](https://github.com/vllm-project/vllm/pull/60670), [#55040](https://github.com/vllm-project/vllm/pull/55040),
  [#56273](https://github.com/vllm-project/vllm/pull/56273), [#69266](https://github.com/vllm-project/vllm/pull/69266),
  [#59442](https://github.com/vllm-project/vllm/pull/59442), [#60997](https://github.com/vllm-project/vllm/pull/60997),
  [#64725](https://github.com/vllm-project/vllm/issues/64725), [#68544](https://github.com/vllm-project/vllm/issues/68544).
- **UNVERIFIED** (search summaries; the pages timed out from here): [vLLM day-0 post](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b),
  [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B),
  [AMD client blog](https://www.amd.com/en/blogs/2026/run-qwen4-35b-a3b-on-amd-ryzen-ai-max-agentic-and-pcs-radeon-gpus.html),
  [AMD Qwen3.6 Instinct day-0](https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-support-for-qwen3-6-on-amd-instinct-gpus.html).
