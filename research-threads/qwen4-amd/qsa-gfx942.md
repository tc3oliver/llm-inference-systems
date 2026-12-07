# QSA on gfx942: the FP8 indexer gate and AITER's sparse prefill

**Run 2026-12-07 on one MI300X per run.** Every container saw only the leased GPU's render
node. Data is in [`data/raw/qsa/`](data/raw/qsa/), with provenance in
[`data/README.md`](data/README.md); scripts are in [`scripts/qsa/`](scripts/qsa/). Labels
follow [`EVIDENCE.md`](../../EVIDENCE.md). These are findings F11 and F12 in
[`FINDINGS.md`](FINDINGS.md). No pull request is open for either.

Two questions, both raised by [`dispatch-map.md`](dispatch-map.md):

- **(a)** An FP8 indexer cache on gfx942 is E4M3FNUZ. vLLM's `_use_aiter_mqa` accepts only
  E4M3FN, so that cache never reaches AITER's scorer. Should it?
- **(b)** AITER ships a gfx942-only FlyDSL `qsa_sparse_prefill`, and no vLLM path calls it. Is it
  worth wiring?

## Results first

- **(a) The gate fix is correct and is not a speed win.** With
  `q.dtype in (torch.bfloat16, current_platform.fp8_dtype())`, AITER takes the FNUZ cache and
  selects exactly the token sets the Triton scorer and an fp64 top-k select. It is slower at most
  decode sizes, and end-to-end decode at 32K, batch 1, is 1.7% slower. GSM8K-50 is identical.
  The narrow gate is, on these numbers, the faster default. A fix is worth proposing only with
  a shape threshold.
- **(b) The AITER prefill kernel is faster than vLLM's Triton kernel at every measured shape.**
  The margin shrinks with context: 2.78x on a 2048-row chunk at 8K, 1.28x at 128K. vLLM's cache
  forces a K/V gather, which costs 43-383 µs per layer and leaves 2.70x at 8K, 1.50x at 32K and
  1.03x at 128K. A prototype in a local vLLM branch routes prefill rows to it for contexts up to
  32K. End to end it cuts TTFT from 0.252 to 0.220 s at 8K and from 0.993 to 0.904 s at 32K, with
  GSM8K-50 unchanged ([Prototype](#prototype-gfx942-prefill-through-aiter)).

## Setup

| | |
|---|---|
| Images | `vllm/vllm-openai-rocm:qwen4` (`f0b1907a237b`, vLLM `0.35.0.dev0+g683f0b06219e`, AITER `0.1.29.post1`); `vllm/vllm-openai-rocm:qwen4-gfx942` (`ef02453dcb40`: the same plus vLLM native extensions rebuilt for gfx942, [`runtime/`](runtime/BUILD.md)) |
| Model | `Qwen/Qwen4-35B-A3B-FP8` `4d35041f`: 10 QSA layers; indexer 4 heads x d128, ratio 4, 2,048-token budget (512 blocks, index row 2,051); attention 16 Q / 2 KV heads, d256 |
| Gate patch | vLLM `origin/main` `978ffa43ba` + 1 line (+ docstring) and a unit test, branch `research/qsa-fnuz-gate` in a local worktree, not pushed. The image's file differs from `main`, so the overlay is the image's `amd/ops/qsa.py` with the same one-line change (sha1 `7ee33b146602`) |
| Upstream check | Nobody fixes the gate: vllm#70211 (Triton scorer tuning) does not touch it, vllm#69266 is FP8 K/V attention, aiter#8570 is a BF16-only gfx942 indexer API, and vLLM `main` still lists `bf16`/`e4m3fn` only. Nobody wires the gfx942 prefill: vllm#67036 wires AITER FlyDSL prefill on gfx950 only, and aiter#7556 (open) makes strided K/V legal on gfx950 only ("no gfx942 GPU run covers them yet"). **Observed**, 2026-12-07 |

## (a) The FP8 indexer gate

### Correctness

Both arms call the same `qsa_select_paged_tokens`. The Triton arm forces `_use_aiter_mqa` to
False, which is what the unpatched gate returns for FNUZ. The inputs are synthetic in Qwen4's
shapes: Gaussian `iid`, and `structured` (low-rank keys with many near-ties). There are 18 cases
(ctx 8K/32K/128K x batch 1/8/32 x two families). In every case the gate opened, the visible
counts matched, and the two scorers' logits differ by at most 3.8e-6 (largest logit 31). All
246 rows selected identical token sets, equal to the fp64 reference top-k. **Observed** on
synthetic data, in both the substituted-top-k run and the native-top-k run. Real activations
were not captured; the GSM8K check below is the real-model test.

### Microbenchmark

The selection call runs as a CUDA graph of 10 calls, with the arm order rotated over 6 rounds
in one process. Values are medians in µs per call. The first table is from
`scorer-gfx942-native-topk.jsonl`: the gfx942 image, vLLM's own C++ top-k.

| ctx | batch | selection, Triton | selection, AITER | Triton/AITER | scorer only, Triton | scorer only, AITER |
|---|---|---|---|---|---|---|
| 8K | 1 | 12.5 | 17.2 | 0.73 | 3.4 | 8.2 |
| 8K | 8 | 13.3 | 19.0 | 0.70 | 3.8 | 9.8 |
| 8K | 32 | 15.4 | 19.2 | 0.80 | 5.7 | 10.0 |
| 32K | 1 | 16.3 | 20.9 | 0.78 | 3.5 | 8.2 |
| 32K | 8 | 20.0 | 25.4 | 0.79 | 6.2 | 10.4 |
| 32K | 32 | 31.4 | 30.5 | 1.03 | 17.0 | 17.0 |
| 128K | 1 | 38.7 | 43.6 | 0.89 | 4.2 | 9.1 |
| 128K | 8 | 51.0 | 52.3 | 0.98 | 16.1 | 18.1 |
| 128K | 32 | 96.7 | 79.8 | 1.21 | 54.9 | 43.2 |

**Measured** (matched in time). The earlier run (`scorer-gfx942.jsonl`, stock image) used
AITER's top-k in both arms because the stock image's C++ top-k has no gfx942 code. It gives the
same ordering, with ratios 0.70-0.85 at batch 1-8, 1.01 at 32x32K and 1.21 at 32x128K. The
scorer-only rows use the call vLLM makes for at most 32 rows (no FlyDSL layout, no tile
override). AITER's scorer has a floor of about 8 µs against Triton's 3-4 µs. That floor
includes casting Q to BF16, which AITER's FP8 path requires. Where the floor comes from inside
the kernel: **Not established**.

### End to end

Arms: `base` serves the image's file and `patched` the overlay. Both run the stock image with
the gfx942 native extensions mounted (the same build later packaged as `qwen4-gfx942`),
`indexer_kv_dtype` fp8, `VLLM_ROCM_USE_AITER` unset, max-model-len 40,960. One server start per
arm, in the order base, patched, patched, base, in one session on one GPU. A probe build of each
arm logged which scorer ran, in graph capture and eagerly: Triton for `base`, AITER for
`patched`. **Observed**.

| | base | patched | patched/base |
|---|---|---|---|
| TPOT, 32,768-token prompt, batch 1, ms (median of 6 requests, 2 starts) | 5.862 | 5.960 | 1.017 |
| GSM8K-50 (seed 0, no thinking, greedy) | 49/50 | 49/50 | same item wrong; completion tokens equal on all 50 |

**Measured** (matched in time; the two starts per arm agree within 0.01 ms). At batch 8 the
medians are 20.52 and 20.47 ms, but per-request TPOT spreads from 8 to 34 ms because the eight
32K prefills interleave with decode. That row cannot resolve a 2% effect and is not quoted as
one. The 0.1 ms batch-1 gap is larger than 10 layers times the microbenchmark's 4.6 µs; the rest
of it is unexplained. **Not established**.

On vLLM `main` the gate also requires `rocm_aiter_ops.is_enabled()` (`VLLM_ROCM_USE_AITER=1`).
The image's gate does not check that, so the arms differ only in the one line.

## (b) AITER's gfx942 sparse prefill

### Microbenchmark

The arms are vLLM's `qsa_sparse_paged_attention` on the paged cache, and AITER's
`qsa_sparse_prefill` with K/V already packed (kernel) or after copying the request's context
K/V out of the cache (+ gather). The selection is synthetic. Runs are eager, with the order
rotated over 6 rounds x 5 iterations. Values are medians in µs.

| ctx | rows (prefix) | Triton | AITER kernel | AITER + gather | gather alone | Triton/kernel | Triton/(kernel + gather) |
|---|---|---|---|---|---|---|---|
| 8K | 2048 (6144) | 1517 | 546 | 562 | 43 | 2.78 | 2.70 |
| 8K | 8192 (0) | 4770 | 1216 | 1242 | 46 | 3.92 | 3.84 |
| 32K | 2048 (30720) | 1782 | 1127 | 1185 | 98 | 1.58 | 1.50 |
| 32K | 32768 (0) | 23359 | 18712 | 18805 | 95 | 1.25 | 1.24 |
| 128K | 2048 (129024) | 1872 | 1458 | 1811 | 383 | 1.28 | 1.03 |
| 128K | 131072 (0) | 104425 | 99742 | 100102 | 368 | 1.05 | 1.04 |

**Measured** (matched in time). Outputs on 64 sampled rows are within 2.3e-3 of an fp32
reference for both kernels. The two kernels' full outputs differ by at most 0.0078, one bf16
ulp at that output magnitude. **Observed**. Events bracket host work, so at 8K the gather partly
overlaps host gaps: kernel plus gather is less than the two times summed.

### What wiring needs

- **Layout.** AITER takes contiguous K and V of shape `[tokens, kv_heads, 256]`. vLLM stores one
  K|V record per token (BLNHC, layers interleaved per block), so K and V are strided views.
  Without an AITER change, every prefill step gathers the prefill requests' whole context. That
  is 2 KiB per token per layer at Qwen4's 2 KV heads, and it grows with context. aiter#7556 adds
  strided K/V, on gfx950 only.
- **Indices.** vLLM's index row (expanded complete blocks, then the open group's tail, then -1;
  width 2,051) is the layout AITER documents. T = 512 is in AITER's 256-1024 range. The
  prototype's unit test and GSM8K run exercise this.
- **Host lengths.** AITER needs per-request host query and prefix lengths. The image's ROCm
  metadata already carries `query_start_loc_cpu` and `seq_lens_cpu`; `main` does not, so the
  prototype adds them.
- **Dtype.** BF16 K/V only, in the image's AITER. AITER `main` adds E4M3FNUZ K/V on gfx942 (#8149).

## Prototype: gfx942 prefill through AITER

A local branch, `research/qsa-gfx942-flydsl-prefill` off vLLM `main` `2e609948d8`, not pushed. It
adds `amd/ops/qsa_aiter_prefill.py`. When `VLLM_ROCM_QSA_AITER_PREFILL=1` (default off), a step's
prefill rows go to AITER under these conditions: gfx942 with the kernel importable, BF16 Q and
K/V, head size 256, at most 16 Q heads per KV head, an index row of 4T+3 with T in 256-1024, and
a summed prefill context of at most `VLLM_ROCM_QSA_AITER_PREFILL_MAX_CONTEXT`. The context is
gathered first; decode rows and every other step stay on Triton. The default limit, 32,768, is
the largest measured context with a clear gain (1.50x with gather). The next measured point,
128K, gives 1.03x; values in between were not measured. The unit test
`tests/models/qwen4_exp/test_qsa_aiter_prefill_amd.py` compares the path against the Triton
kernel on one to three requests with prefixes. The image overlay is the image's `amd/qsa.py`
with the same call site plus the new module.

**Unit test.** It passes 4/4 on gfx942 in the `qwen4-gfx942` image with the new module mounted:
a gate test and three Triton comparisons at atol/rtol 1.6e-2. **Observed**. That is not a
measurement.

**End to end.** The `qwen4-gfx942` image with the prototype overlaid; the two arms differ only in
the flag. One GPU, one server start per round, order off, on, on, off. Max-num-batched-tokens is
16,384, so the 32K prompt arrives as two chunks, both within the 32,768 limit. Each `on` start
logged that the AITER path ran. **Observed**.

| | off (Triton) | on (AITER) | off/on |
|---|---|---|---|
| TTFT, 8,192-token prompt, s (median of 8 warm requests, 2 starts) | 0.252 | 0.220 | 1.145 |
| TTFT, 32,000-token prompt, s (same) | 0.993 | 0.904 | 1.099 |
| GSM8K-50 (seed 0, no thinking, greedy) | 49/50 | 49/50 | same item wrong; completion tokens equal on 16 of 50 |

**Measured** (matched in time; the two starts per arm agree within 3 ms at 8K and 13 ms at
32K). TTFT falls by 32 ms at 8K and 89 ms at 32K: 13% and 9% of the whole first-token time. The
whole time also includes 30 GDN layers, MoE and the indexer, so this is the attention kernel's
gain diluted by the rest of the model. The kernel attribution itself (10 layers times the
microbenchmark's per-layer difference) is **Inferred**. Greedy outputs differ on 34 of 50
GSM8K items in length, which is expected when attention numerics change by an ulp. The score is
unchanged, but one seed of 50 items cannot show that quality is equal. **Not established** beyond
that.

Not run yet: prefill under concurrent decode (mixed batches), contexts between 32K and 128K
with a raised limit, and prefix-cache hits (where the gather copies the cached prefix too).

## Limitations

- One GPU model (MI300X), one image build, one session per table.
- All microbenchmark inputs and selections are synthetic. The real-model checks are GSM8K-50
  (one seed, no thinking) and the probe logs.
- The gate's end-to-end check covers decode at 32K only; prefill-heavy and long-decode mixes were
  not run.
- The stock-image scorer rows substitute AITER's top-k for vLLM's; the native-top-k rows replace
  them for quoting.
