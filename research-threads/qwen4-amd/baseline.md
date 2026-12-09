# Baseline: Qwen4-35B-A3B-FP8 on one MI300X (vLLM, stock recipe)

**Status: measured 2026-12-07.** Smoke, correctness, a serving matrix with AITER off and on (MTP off) and MTP off, k=1
and k=3 (AITER off), and the op-registry diff. Not done here: AITER on with MTP, TP=2 (see Not established). Labels
follow [`EVIDENCE.md`](../../EVIDENCE.md). Raw rows and provenance: [`data/README.md`](data/README.md#rawbaseline). The kernel
profile that goes with it is [`kernel-profile.md`](kernel-profile.md).

## Setup

- Hardware: one MI300X (gfx942), one GPU per run. Each run's container saw only its leased GPU; the in-container
  device count and PCI bus id were checked against the lease for every serving run. Host driver 6.16.13.
- Image: `vllm/vllm-openai-rocm:qwen4-gfx942` (id `ef02453dcb40`), the stock `qwen4` image with native extensions rebuilt for
  gfx942 ([`runtime/BUILD.md`](runtime/BUILD.md)). vLLM `0.35.0.dev0+g683f0b06219e`, AITER `0.1.29.post1`, torch
  `2.13.0+rocm10.0.0`, Triton `3.8.0`, FlyDSL `0.5.0`, transformers `5.24.1`, Python 3.14.
- Model: `Qwen/Qwen4-35B-A3B-FP8` revision `4d35041f`. Launch (flags are the in-image defaults; the in-image
  parsers are named `qwen4`): `vllm serve <model> --served-model-name qwen4 --trust-remote-code --max-model-len 16384
  --tool-call-parser qwen4 --reasoning-parser qwen4 --enable-auto-tool-choice`, plus
  `--speculative-config '{"method":"mtp","num_speculative_tokens":K}'` for MTP and `VLLM_ROCM_USE_AITER=1` for the AITER
  arm. Everything else is default: prefix caching on, chunked prefill, `max_num_batched_tokens` 16384, KV cache dtype
  `auto`, cudagraph mode `FULL_AND_PIECEWISE`. `--trust-remote-code` is required; without it the processor fails to load.
- Client: `vllm bench serve`, random dataset, `--ignore-eos`, OSL 256, ISL 1024 and 8192, concurrency 1/8/32 with 16/48/128
  prompts, 2 warmups, seeds 0/1/2 as three repeats (a different seed gives different random prompts, so no prefix-cache hits
  across repeats). Sampling is the model's `generation_config` default (the server logs the override).

## Observed: the stock image does not run on MI300X

The `qwen4` image's `_C`, `_C_stable_libtorch`, `_moe_C_stable_libtorch` and `_rocm_C` extensions carry gfx950 code objects
only. The first MoE forward on gfx942 fails with `hipErrorInvalidImage` ("No compatible code objects found ... Rebuild the
application with option --offload-arch=gfx942"), with and without `VLLM_ROCM_USE_AITER=1`; several launch attempts failed
before this was isolated with a standalone `fused_experts` call. Triton, AITER JIT and plain torch ops work. Every number
below uses the rebuilt extensions, which are upstream csrc at the image's base commit, not the (private) csrc the image's
Python was built against. **Not established:** that the rebuilt ops behave identically to the original gfx950 ones;
GSM8K and the tool check below are the only end-to-end evidence.

## Observed: dispatch and fallback inventory (startup logs)

| item | AITER off (default) | AITER on |
|---|---|---|
| LM full-attention layers (10) | `QWEN4_EXP_QSA_TRITON` + `QWEN4_EXP_QSA_INDEXER` | same |
| linear-attention layers (30) | `GDN_ATTN`, Triton/FLA GDN prefill kernel | `GDN_ATTN`; a FlyDSL GDN kernel (`chunk_gdn_fwd_h_flydsl_opt`) JIT-compiles during inference |
| routed MoE (40 layers) | `TritonExperts` fp8 (`e4m3fnuz`), default config | `AiterFp8BlockExperts` (CK) |
| non-MoE linears (585 modules) | BF16 "unquantized"; decode GEMMs via `wvSplitK` skinny kernels | BF16; 329 rather than 485 GEMM launches per c1 decode step (see `kernel-profile.md`) |
| vision tower attention | `FLASH_ATTN` | `ROCM_AITER_FA` |
| PLE table | `Qwen4ExpPLEFp8EmbeddingMethod`, pinned host memory | same |
| MTP draft (k>=1) | QSA Triton + indexer, one `TritonExperts` MoE layer, 17 BF16 linears | not run |
| cudagraphs | piecewise 51 sizes + full 51 sizes, about 10 GiB | same |

Warnings and declines, quoted from the logs:

- `Using default MoE config ... E=256,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json` not found
  (AITER off). The Triton MoE kernel runs untuned.
- `amd-kernels QSA sparse prefill declined` and `... sparse decode declined: needs gfx950 and FlyDSL`. QSA falls back to
  vLLM's Triton kernels on gfx942, in both arms.
- `lm_head skinny-GEMM guard engaged`: the 1.02 GB LM head (248320 x 2048, BF16) exceeds the skinny-GEMM weight cap and takes
  the generic GEMM at n=2.
- `Triton kernel JIT compilation during inference` for the QSA indexer and split-K kernels, `chunk_fwd_kernel_o_opt_vk`, and
  (AITER on) the FlyDSL GDN kernel. These latency spikes land on the first request of a shape, which is why the
  matrix uses 2 warmups.
- GELU tanh falls back to the exact form (vision tower only); a slow tokenizer is used.

Memory (Observed, `max_model_len` 16384): weights 37.5 GiB (37.9 AITER on, 38.8 with the MTP head). Available KV cache 148 GiB,
3.52 M tokens (AITER on, k=0); 148 GiB, 2.84 M tokens (AITER off, MTP k=1). A first AITER-off smoke on a GPU shared
with other jobs reported 114.7 GiB, so the KV figure depends on what else holds memory.

## Correctness

Run with MTP off, AITER off, on a GPU that was shared with other jobs at the time (see Failures). Accuracy does not depend on that;
no timing comes from these runs. The repo's `evals` harness, seed 0, temperature 0.

| check | n | result | evidence |
|---|---:|---|---|
| chat completion, reasoning parser | 1 | valid answer, reasoning split out | **Observed** |
| tool call, `qwen4` parser | 1 | one well-formed call, arguments valid JSON | **Observed** |
| tool-call task (`evals` tools), thinking off | 50 | 0.84 (Wilson 0.71 to 0.92) | **Measured** |
| GSM8K, thinking off, max 4096 tokens | 50 | 0.98 (0.90 to 1.00) | **Measured** |
| GSM8K, thinking on, max 8192 tokens | 20 | 1.00 (0.84 to 1.00) | **Measured** |

**Not established:** MTP-on and AITER-on accuracy (neither was run here), the full 1319-question GSM8K, image input, long-context
retrieval. No prompt or completion text is kept in the repository.

## Serving matrix

All cells: three repeats, one GPU, medians over repeats of per-run medians. Full rows (p90/p99, throughput, token counts) are in
`data/raw/baseline/perf-matrix.jsonl`. TPOT is the client's time per output token after the first; ITL is the gap between
streamed chunks, which is larger than TPOT under MTP because several tokens arrive in one chunk.

| config | ISL | conc | n | out tok/s (median, range) | TTFT ms | TPOT ms | ITL ms | accepted len |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| a0-mtp0 | 1024 | 1 | 3 | 165 (165-165) | 76 | 5.8 | 5.8 | null |
| a0-mtp0 | 1024 | 8 | 3 | 819 (817-819) | 279 | 8.7 | 8.7 | null |
| a0-mtp0 | 1024 | 32 | 3 | 1902 (1829-1909) | 676 | 14.2 | 13.2 | null |
| a0-mtp0 | 8192 | 1 | 3 | 135 (132-139) | 267 | 5.9 | 5.9 | null |
| a0-mtp0 | 8192 | 8 | 3 | 521 (519-550) | 468 | 12.6 | 8.8 | null |
| a0-mtp0 | 8192 | 32 | 3 | 946 (940-963) | 1205 | 29.7 | 12.7 | null |
| a0-mtp0-ctl1 | 1024 | 1 | 3 | 165 (165-165) | 78 | 5.8 | 5.8 | null |
| a0-mtp0-ctl1 | 1024 | 32 | 3 | 1885 (1804-1908) | 676 | 14.2 | 13.2 | null |
| a0-mtp0-ctl1 | 8192 | 1 | 3 | 135 (132-140) | 267 | 5.8 | 5.8 | null |
| a0-mtp0-ctl2 | 1024 | 1 | 3 | 166 (166-166) | 76 | 5.8 | 5.8 | null |
| a0-mtp0-ctl2 | 1024 | 32 | 3 | 1881 (1793-1889) | 684 | 14.3 | 13.3 | null |
| a0-mtp0-ctl2 | 8192 | 1 | 3 | 135 (132-139) | 267 | 5.9 | 5.9 | null |
| a0-mtp1 | 1024 | 1 | 3 | 234 (224-245) | 85 | 3.8 | 6.7 | 1.70 |
| a0-mtp1 | 1024 | 8 | 3 | 932 (887-977) | 98 | 7.7 | 10.4 | 1.64 |
| a0-mtp1 | 1024 | 32 | 3 | 1910 (1836-1944) | 187 | 14.0 | 16.5 | 1.67 |
| a0-mtp1 | 8192 | 1 | 3 | 177 (170-184) | 265 | 3.9 | 6.8 | 1.70 |
| a0-mtp1 | 8192 | 8 | 3 | 622 (594-633) | 286 | 10.6 | 10.3 | 1.72 |
| a0-mtp1 | 8192 | 32 | 3 | 985 (981-999) | 545 | 29.8 | 16.5 | 1.70 |
| a0-mtp3 | 1024 | 1 | 3 | 230 (222-244) | 87 | 4.0 | 8.4 | 2.10 |
| a0-mtp3 | 1024 | 8 | 3 | 902 (879-908) | 101 | 8.1 | 13.7 | 2.11 |
| a0-mtp3 | 1024 | 32 | 3 | 1870 (1803-1929) | 171 | 13.5 | 23.4 | 2.16 |
| a0-mtp3 | 8192 | 1 | 3 | 185 (180-189) | 271 | 4.1 | 8.5 | 2.28 |
| a0-mtp3 | 8192 | 8 | 3 | 607 (598-634) | 296 | 9.6 | 13.3 | 2.34 |
| a0-mtp3 | 8192 | 32 | 3 | 972 (919-979) | 560 | 28.6 | 23.4 | 2.20 |
| a1-mtp0 | 1024 | 1 | 3 | 203 (202-203) | 86 | 4.6 | 4.6 | null |
| a1-mtp0 | 1024 | 8 | 3 | 862 (846-876) | 262 | 8.3 | 8.3 | null |
| a1-mtp0 | 1024 | 32 | 3 | 2159 (2057-2192) | 585 | 12.5 | 11.4 | null |
| a1-mtp0 | 8192 | 1 | 3 | 161 (157-167) | 249 | 4.7 | 4.7 | null |
| a1-mtp0 | 8192 | 8 | 3 | 552 (540-583) | 464 | 11.9 | 8.3 | null |
| a1-mtp0 | 8192 | 32 | 3 | 1036 (1017-1073) | 1250 | 28.2 | 11.2 | null |
failed: 0

`a0` is AITER off, `a1` AITER on, `mtpK` the number of speculative tokens, `ctl1`/`ctl2` MTP-off control cells run on the same GPU
as the MTP arms, before and after them. The accepted length is mean tokens per verify step (1 + accepted drafts), from the server's
`/metrics` counters across each run.

### Derived: what AITER and MTP buy

| comparison | cell | ratio |
|---|---|---:|
| AITER on / off, MTP off | ISL 1024, c1 | 203 / 165 = 1.23x |
| | ISL 8192, c1 | 161 / 135 = 1.19x |
| | ISL 1024, c32 | 2159 / 1902 = 1.14x |
| | ISL 8192, c32 | 1036 / 946 = 1.10x |
| MTP k=1 / same-GPU control | ISL 1024, c1 | 234 / 165.5 = 1.41x |
| | ISL 8192, c1 | 177 / 135 = 1.31x |
| | ISL 1024, c32 | 1910 / 1883 = 1.01x |
| MTP k=3 / same-GPU control | ISL 1024, c1 | 230 / 165.5 = 1.39x |
| | ISL 8192, c1 | 185 / 135 = 1.37x |
| | ISL 1024, c32 | 1870 / 1883 = 0.99x |

The control cells before and after the MTP arms agree to within 1% (165 and 166 tok/s at c1), so the GPU did not drift across the
session. The AITER pair ran on one GPU back to back (off first), not interleaved; the MTP arms and their controls ran on a second GPU.

- **Measured.** MTP helps at low concurrency and does nothing at c32, where the batch already fills the matrix units. k=3 does
  not beat k=1: the accepted length rises from 1.7 to 2.1 to 2.3, but each verify step costs more.
- **Caveat that matters.** The prompts are random tokens, so the acceptance numbers describe the MTP head on random text
  continuations, not on real prompts. A random-token workload may understate or overstate acceptance for code or chat.
  **Not established:** the acceptance rate on real traffic.
- **Explained (F40, [`mtp-variance.md`](mtp-variance.md) section 2).** Median TTFT at c8 and c32 is 3 to 4 times lower in the MTP arms than in
  the MTP-off arm (98 vs 279 ms at ISL 1024 c8; 187 vs 676 ms at c32) because fixed-length requests (`--ignore-eos`, no length range) finish in
  lockstep without MTP, so the 8 replacements are prefilled as one batch; MTP desynchronizes completions and each replacement is prefilled alone.
  With output lengths varied (`--random-range-ratio 0.5`) the MTP-off median TTFT is 88 ms, level with MTP. **Measured** (matched pair, two
  GPUs at the same time). The MTP TTFT advantage in the table above is a workload-shape effect, not faster prefill.

## Failures and unsupported cells

- Stock image on gfx942: see above. Several launches failed before the cause was isolated: no processor without `--trust-remote-code`, then the
  gfx950-only extensions, and once a transient Triton `hip_utils` build error that did not recur.
- **Invalidated runs.** The first MTP-off matrix (partially complete) and the correctness runs used
  `HIP_VISIBLE_DEVICES` with all of `/dev/dri` mounted; the container's HIP index does not match the host index on this machine,
  so those runs overlapped other jobs. The matrix rows were discarded; the accuracy results were kept and labelled. Every row
  in `perf-matrix.jsonl` is from a run whose container saw exactly its leased GPU, checked by PCI bus id.
- Not run: AITER on with MTP k=1/k=3 (profiles exist, serving cells do not), TP=2 vs TP=1 at c32, MTP and AITER accuracy,
  the playbook's cold/warm prefix split and 32K prompt (the matrix has prefix caching on and random prompts, so the prefix cache is never hit).
- No cell failed, OOM-ed or returned errors: 90 of 90 runs completed with 0 failed requests.

## Observed: native op registry, stock vs rebuilt

Of 294 `torch.ops._C/_moe_C/_rocm_C` names referenced by the image's Python, 179 are missing from the stock files and 175
from the rebuilt ones; the rest are CPU, XPU, CUTLASS or NVIDIA-only, or behind `is_cuda()`. The rebuilt files add six
`octave_*` KV-cache ops the stock file lacks and lack two Kimi-K3 KDA ops. Detail in [`runtime/BUILD.md`](runtime/BUILD.md),
rows in `data/raw/baseline/opdiff.jsonl`. Octave KV was not run.

## Open questions for profiling

1. Decode at c1 runs at about 1160 to 1390 kernel launches per step; whether the step is bound by launch count rather than bytes
   is what [`kernel-profile.md`](kernel-profile.md) asks first.
2. ~~What is the TTFT difference between MTP and non-MTP at c8/c32?~~ Answered in [`mtp-variance.md`](mtp-variance.md): a lockstep artefact of fixed-length requests.
3. AITER on gives +23% at c1 but little at c32 for the dense GEMMs; which AITER ops are active at which M?
4. QSA sparse prefill/decode fall back to Triton, and the Triton MoE config is missing: how much of 8K prefill do they own?
5. MTP acceptance on real prompts, not random tokens.
