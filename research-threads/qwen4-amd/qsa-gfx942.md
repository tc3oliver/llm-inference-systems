# QSA on gfx942: the FP8 indexer gate and AITER's sparse prefill

**Run 2026-12-07 on one MI300X per run.** Every container saw only the leased GPU's render
node. Data is in [`data/raw/qsa/`](data/raw/qsa/), with provenance in
[`data/README.md`](data/README.md); scripts are in [`scripts/qsa/`](scripts/qsa/). Labels
follow [`EVIDENCE.md`](../../EVIDENCE.md). These are findings F11, F12, F30 and a follow-up in
[`FINDINGS.md`](FINDINGS.md). No pull request is open for any of them.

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
- **(F30) With every prefill sent to AITER, TTFT still falls at 128K (4.247 → 3.968 s, 1.07x), and
  mixed batches gain without a decode cost. A prefix-cache hit is 4% slower.** The microbenchmark
  shows no crossover up to 128K. The prefix-hit regression is unexplained, and an open gfx950
  pull request claims the same vLLM call site
  ([Threshold and serving scenarios](#threshold-and-serving-scenarios-f30)).
- **AITER side: a 304-CU calibration and the per-head split.**
  - A 304-CU routing calibration of the kernel gains a geomean 1.06x over the shipped 80-CU row
    across 28 shapes: up to 1.48x, and 2.4% slower at its worst shape.
  - aiter#7556's strided K/V runs on gfx942 once its gfx950-only rule is lifted. Its microbenchmark
    gain comes from splitting the two KV heads into separate calls, not from the stride.
  - In serving, the split alone gains 2.4% at 32K. vLLM's padded pages make the pool unusable
    as-is, and the prefix-hit regression remains
    ([304-CU calibration and strided K/V](#304-cu-calibration-and-strided-kv-aiter-side)).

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

### Threshold and serving scenarios (F30)

The branch then changed in two ways. The flag is gone: the route is on by default on gfx942
when AITER's kernel imports and `VLLM_BATCH_INVARIANT` is off. The limit became a constant,
`MAX_CONTEXT_TOKENS`. `serves()` also refuses under stream capture. The QSA attention op is a
registered splitting op (`vllm::qwen4_exp_qsa_with_output`), so prefill runs eagerly anyway
(source read). **Observed**.

**Microbenchmark, 16K-128K** (`prefill-threshold-gfx942.jsonl`; same protocol as above).

| ctx | chunk 2,048: Triton / AITER+gather | chunk 16,384: Triton / AITER+gather |
|---|---|---|
| 16K | 1.89x | 1.68x |
| 32K | 1.49x | 1.12x |
| 48K | 1.36x | 1.10x |
| 64K | 1.20x | 1.08x |
| 96K | 1.13x | 1.06x |
| 128K | 1.03x | 1.03x |

The gather grows from 60 µs at 16K to 377 µs at 128K and is most of the shrinking margin at a
2,048-row chunk. The AITER output differs from Triton's by at most 7.8e-3 (at 16K, chunk 16,384);
elsewhere by at most 2.0e-3. **Measured** (matched in time); correctness is **Observed** on
synthetic inputs. No crossover below 128K, so the constant was raised to 131,072, the measured
range. It also bounds the gather's transient K/V copy (about 256 MiB per layer call at 128K),
which vLLM's startup memory profile does not see. **Derived**.

**End to end** (`e2e-prefill-threshold/`). The `qwen4-gfx942` image; `off` serves the image's QSA
files, while `on` overlays the prototype with the limit lifted, so every prefill takes AITER.
Max-model-len 131,072, max-num-batched-tokens 16,384, one GPU, rounds off, on, on, off.

| | off (Triton) | on (AITER) | off/on |
|---|---|---|---|
| TTFT 8,192 tokens, s | 0.255 | 0.221 | 1.156 |
| TTFT 32,000 tokens, s | 1.010 | 0.913 | 1.106 |
| TTFT 64,000 tokens, s | 2.063 | 1.899 | 1.087 |
| TTFT 128,000 tokens, s | 4.247 | 3.968 | 1.070 |
| Mixed: 16K prompt's TTFT under 8 decoding streams, s | 0.515 | 0.450 | 1.144 |
| Mixed: decode TPOT of the 8 streams, ms | 9.11 | 9.01 | 1.011 |
| Prefix hit: 18K prompt resent (about 2K recomputed), TTFT, s (reps 1-3) | 0.0897 | 0.0932 | 0.962 |
| GSM8K-50 | 49/50 | 49/50 | lengths differ on 34/50 |

Medians over the two starts per arm (8 requests per cell, 6 for the prefix hit; 64 decode streams for TPOT). The
ordering holds in every round for every row: the `on` rounds are faster on every TTFT row and
slower on the prefix hit. **Measured** (matched in time). In both `off` rounds the first
prefix-hit request ran at cold-prefill time, so rep 0 is excluded from that row. Each `on` start
logged the AITER path; the `off` starts did not. **Observed**.

The prefix-hit row contradicts the microbenchmark, where attention alone is 1.89x faster at a
2,048-row chunk over a 16K context. Two candidates are AITER's host-side plan work per call and
the gather of the whole cached prefix, about 18K tokens per layer. No control here separates
them: **Not established**. (The timed split below now attributes the loss to host time:
see "Where the prefix-hit TTFT goes".) The completions of the two prefix requests differ in the `off` arm
too (6 of 8), so per-request bit-exactness does not hold even on the baseline. **Observed**.

Not checked on hardware: gfx950 and CUDA. There the route is unreachable (`_kernel()` returns
None unless ROCm and gfx942), and the forward keeps its single Triton call. That is a source
read, not a run.

### 304-CU calibration and strided K/V (AITER side)

AITER calibrates `qsa_sparse_prefill` per platform in `PLATFORMS[("gfx942", 80)]`
(`aiter/ops/flydsl/kernels/qsa/sparse_prefill_common.py`); MI300X has 304 CUs, so these are the
80-CU costs scaled by CU count. Every field can be overridden through `AITER_QSA_PLATFORM`.
`../scripts/qsa/platform_sweep.py` times the kernel on packed K/V under each override, the
configurations rotating every round, and checks each output against an FP32 reference and
bitwise against the default.

**Sweeps 1-3** (`aiter-platform-sweep/sweep1-3.jsonl`) varied the cost fields one at a time and
in pairs. Only the routing between the union and direct paths moved anything: forcing the union
path gave 1.49x at a 16K full prefill. The candidate `cand_a` is `union_min_rows=4096`,
`pack_tokens_per_row=0`, `union_ratio=5`. **Measured** (matched in time).

**Sweep 4** (`sweep4.jsonl`): 28 shapes, ctx 8K-128K, chunks 2,048/4,096/8,192/16,384 rows,
8 rounds of 40 samples. Speedup over the shipped 80-CU row:

| config | geomean | min (shape) | max (shape) |
|---|---|---|---|
| `cand_a` | 1.061 | 0.976 (32K, 8,192) | 1.482 (16K, 16,384) |
| `cand_a`, `union_ratio=4` | 1.058 | 0.991 | 1.478 |
| `cand_a`, `union_ratio=6` | 1.019 | 0.698 (48K, 4,096) | 1.475 |

`cand_a` gains 1.40x and 1.48x at 16K with 8,192- and 16,384-row chunks, 1.15-1.17x at 4,096-row
chunks up to 16K, and 1.02-1.08x at 2,048-row chunks at every context. Its worst shape is 2.4%
slower. `union_ratio` is a cliff: 4 loses most of the 32K/16,384 gain (1.022 against 1.152),
and 6 is 30% slower at 48K/4,096. Every output is finite, and every config's maximum error
against the reference is 2.3e-3, the default's. **Measured** (matched in time); correctness
**Observed** on synthetic inputs.

**Strided K/V on gfx942.** aiter#7556 (open, gfx950 only) reads K/V in place through a
paged pool and a per-token slot table. One rule refuses it off gfx950. With that rule lifted
locally (no other change; flydsl 0.5.3), the op runs on gfx942. `qsa_paged_kv_pool` needs a
token's KV heads to be dense. vLLM's Qwen4 cache keeps K|V per head, so the two-head cache is
refused, but each KV head alone is a pool. The arm `aiter_pool` therefore runs once per KV
head, with q sliced to that head's 8 query heads.

Microbenchmark (`strided2-default-gfx942.jsonl`, `strided2-cand_a-gfx942.jsonl`; one process per
config, all arms interleaved, 30 samples). `aiter_kernel_perhead` is the control: the same
per-head split on packed contiguous K/V.

| ctx, chunk | gather + HK=2 call / pool | HK=2 call / per-head packed | pool / per-head packed |
|---|---|---|---|
| 8K, 2,048 | 0.92 | 0.89 | 0.99 |
| 8K, 16,384 | 0.85 | 0.85 | 1.01 |
| 16K, 2,048 | 1.29 | 1.28 | 1.02 |
| 16K, 16,384 | 1.36 | 1.34 | 1.00 |
| 32K, 2,048 | 1.34 | 1.30 | 1.01 |
| 32K, 16,384 | 1.22 | 1.21 | 1.00 |
| 64K, 2,048 | 1.40 | 1.26 | 1.00 |
| 64K, 16,384 | 1.15 | 1.14 | 1.01 |
| 128K, 2,048 | 1.16 | 1.16 | 1.25 |
| 128K, 16,384 | 1.16 | 1.13 | 1.00 |

(Default calibration. Pool and per-head outputs are bitwise equal to the packed HK=2 kernel at
every shape.) The pool is 1.15-1.40x faster than gather plus one call from 16K up. Almost all of
that is the split, not the stride: two HK=1 calls beat one HK=2 call by the same margin on packed
K/V, and the pool matches the per-head packed control within 2%. The exception is 128K with a
2,048-row chunk, where the pool is 25% slower than the control. **Measured** (matched in time).
Building the slot table costs about 160-185 µs per call, eager. Why the HK=2 schedule loses to
two HK=1 launches on gfx942 is **Not established**.

**The pool does not apply to vLLM's real cache.** The pool requires a page to hold a multiple of
four pool rows. In the served model, the QSA layer's per-head view is `(blocks, 1088, 1, 256)`,
with a block stride of 11,050 rows. The page is padded to the hybrid page size, and 11,050 is 2 mod 4. Every pool
arm in the server fell back to the gather. **Observed** (server log). Making the kernels accept
unaligned pool rows touches the slot-table path of the prepare, union and direct kernels. A
partial local patch exists and is untested: **Not established**.

**End to end, per-head split** (`e2e-prefill-perhead/`). Since the pool cannot run on the served
cache, the served arm tests the part of the microbenchmark gain that does not need it: the
split. The image and its stock AITER are used. `gather` is the F30 prototype (gather, one HK=2
call). `perhead` gathers each KV head separately, so the bytes are the same, and makes one HK=1
call per head. Rounds: off, gather, perhead, perhead, gather, off; otherwise as F30.

| | off (Triton) | gather | perhead | gather/perhead |
|---|---|---|---|---|
| TTFT 8,192 tokens, s | 0.2522 | 0.2188 | 0.2211 | 0.989 |
| TTFT 32,000 tokens, s | 0.9864 | 0.9040 | 0.8830 | 1.024 |
| Prefix: 18K cold, s | 0.5610 | 0.5027 | 0.4975 | 1.011 |
| Prefix hit (about 2K recomputed), s, reps 1-3 | 0.0883 | 0.0966 | 0.0978 | 0.988 |

Medians over the two starts per arm (8 requests per TTFT cell, 6 for the hit). At 32K the split
gains 2.4%, and both perhead rounds beat both gather rounds. It does not help at 8K, as the
microbenchmark predicts. The prefix-hit regression reproduces in both AITER arms and in every
round: 0.094-0.100 s against 0.088 s off, about 9%, larger than F30's 4%. The split leaves it
unchanged. **Measured** (matched in time). Each start logged 18 requests, and every AITER start
logged its path line. **Observed**. Whether removing the gather would close the prefix-hit gap
stays untested on the served cache: **Not established**.

### Why one HK=2 call loses to two HK=1 calls (F47; draft ROCm/aiter#9384, open at the time of writing)

The strided microbenchmark above left this **Not established**. `data/raw/qsa/hk2-profile/` profiles it
with rocprofv3 on `prefill_bench.py`-style shapes (packed contiguous K/V, 2,048-row chunk unless
stated), stock AITER 0.1.29.post1 and AITER `main` at `f3f7f029a`, one GPU per arm.

**Where the time goes.** Kernel trace, 16K context: one HK=2 call is 807 µs of kernel time, two
HK=1 calls 616 µs. The whole difference is `sparse_prefill_direct_packed_bf16_d256`: 759 µs for the
HK=2 launch (grid 2048 x 128) against 263 µs per HK=1 launch (grid 1024 x 128). The prepare, union
and pack kernels are the same size in both arms. Both use 124 VGPR and 132 AGPR, one wave per
workgroup, so neither register use nor the shape of the grid differs. **Observed.**

**Counters** (`counters.jsonl`, same kernels, summed over one call; the `hk1x2` rows are ONE
HK=1 call, so two calls move twice its request counts; HK=2 first):

| ctx | L2 hit HK=2 | L2 hit one HK=1 call | DRAM read requests HK=2 | one HK=1 call |
|---|---|---|---|---|
| 8K | 85.9% | 97.8% | 9.1 M | 0.65 M |
| 16K | 60.0% | 85.4% | 26.4 M | 4.8 M |
| 32K | 42.5% | 63.8% | 38.5 M | 12.1 M |

At 16K the HK=2 call reads 26.4 / (2 x 4.8) = 2.8x the DRAM requests of two HK=1 calls. Total L2
requests of the HK=2 call are about equal to those of two HK=1 calls, so HK=2 does not ask for
more data. It misses more of it in
L2. VALU and MFMA utilisation fall with it (VALUBusy, a per-call ratio, at 16K: 23.8% for an HK=1 call, 13.6%
for HK=2). At 8K the working set still fits and the HK=2 call wins. **Observed.**

**Inferred cause, then a test.** PK/PV are written head-interleaved: a head's 512-byte chunk is
followed by the other head's. That halves the density of one head's lines in the cache and strides
each wave's reads at 1 KB. The cause is **Inferred**, because the counters do not name it. The
test is to change only the layout. Each head now owns one contiguous plane, so the per-head loads
have the HK=1 strides (pack targets and the key/value load offsets in
`sparse_prefill_direct_packed.py`; one extra `PACKED` kernel argument; 31 insertions, 24
deletions). With the layout changed, the L2 hit rate of the HK=2 call goes to 81.4% at 16K and
59.0% at 32K, and its DRAM read requests to 12.2 M and 27.4 M. Two HK=1 calls make 9.6 M and 24.1 M
(twice 4.8 M and 12.1 M), so the call is most of the way there, and this supports the cause. **Measured.** The counter run on the changed layout covers
16K and 32K only.

**Result** (`timing.jsonl`; main and the change in the same session on two GPUs; median µs of a
whole `qsa_sparse_prefill` call; 2,048-row chunk unless stated):

| shape | main HK=2 | main 2xHK=1 | changed HK=2 | changed 2xHK=1 | changed HK=2 / main HK=2 |
|---|---|---|---|---|---|
| 8K | 555 | 575 | 543 | 584 | 0.98 |
| 16K | 847 | 627 | 567 | 616 | 0.67 |
| 32K | 1121 | 840 | 873 | 830 | 0.78 |
| 64K | 1382 | 1060 | 1076 | 1061 | 0.78 |
| 128K | 1388 | 830 | 1383 | 834 | 1.00 |
| 16K, 16,384 rows | 6151 | 4390 | 4861 | 4364 | 0.79 |
| 32K, 16,384 rows | 11277 | 9097 | 10025 | 9162 | 0.89 |

At 16K the HK=2 call is now 8% faster than two HK=1 calls (it was 35% slower). At 32K and 64K it
is within 5% and 1%. 8K is not slower. The output is bitwise identical to unmodified main at every
shape (equal hashes), and to the two-call output. The BF16 functional cases with HK above one
(HK=2 ragged, HK=16 chunk, both kv_slots HK=2 cases) and the HK=1 cases run with the same errors
as main, and batch invariance holds. The change is committed locally on a branch off `main`, not
pushed. **Measured** (matched in time).

**One-GPU interleaved repeat** (`interleaved-one-gpu.jsonl`; main and the change alternating on
one GPU, three rounds each, 2,048-row chunk). Speedup of the HK=2 call, main over the change
(median of three): 1.04x at 8K, 1.50x at 16K, 1.37x at 32K, 1.33x at 64K. Main's HK=2 call is 1.38x,
1.41x and 1.34x slower than two HK=1 calls at 16K, 32K, 64K; the change's is 0.94x, 1.04x and 1.01x.
The HK=2 and the two-call outputs have the same hashes in both builds at every shape, so HK=1 and
HK=2 are bitwise equal to main. A new op_test, `test_qsa_head_split`, checks that one HK>1 call
equals the HK=1 calls per KV head bit for bit; it passes on main as well, so it guards the head
indexing and does not tell the two layouts apart. **Measured** (matched in time).

**Not closed.**
- At 128K the call takes the raw-K/V path (the pack budget is exceeded), which this change does not
  touch, and HK=2 stays 1.66x slower than two calls. Raising `pack_tokens_per_row` to 64 puts it on
  the packed path: main HK=2 1639 µs, changed 1368 µs, two calls 1442 µs. The packed read is then
  the better path at HK=2 with the new layout. Whether that threshold should move is not tested
  beyond these two shapes.
- With 16,384-row chunks the HK=2 call is still 9-11% slower than two calls at 16K and 32K, and 5%
  at 32K with 2,048 rows. The remaining gap is not attributed.
- A tried alternative, remapping CTA ids so that each XCD sees both heads, did not help (16K
  2,048 rows: 835 µs against 847 µs on main) and is not part of the change. **Measured.**
- The model's real cache is per-head already after the gather, and the serving test above showed the
  split gains 2.4% at 32K. This change makes the single call competitive with the split at
  16K-64K, so the serving gain from it is expected to be a fraction of that, and was not measured
  end to end.

### Where the prefix-hit TTFT goes

**Result.** On a prefix hit the AITER arms lose time on the host, not on the GPU. Per hit step, the
GPU kernel time of the QSA layers is about equal in all three arms. The hit step is bound by
host launch time. Within it, AITER's host work costs more than the Triton call it replaces:
- the plan in AITER's FlyDSL wrapper;
- the per-layer build of the gather index;
- a further residual outside the QSA op.

That host time adds up to the measured TTFT delta. **Measured**. The residual is not attributed.

Setup: `data/raw/qsa/prefix-hit-trace/`, made by `scripts/qsa/prefix_hit_trace.sh` on the
`qwen4-gfx942` image. It uses the overlays of `e2e-prefill-perhead/`, one GPU, rounds off,
gather, perhead, perhead, gather, off, and one server start per round. Each rep is a cold
16,000+2,000-word prompt (18,000 tokens) and then the same prompt again. The hit's prefill step
recomputes 592 tokens. That step went through all ten QSA layers on the AITER route. Every
server logged the expected number of requests (10, 16, 16 per start).

Three passes were run:
1. **torch profiler** with stack, for one hit per round (`trace-summary.jsonl`). It shows
   structure: what each layer calls, the launch counts and the GPU kernel times. The profiler
   inflates host time about 2.4x: the off step takes 185 ms profiled and 76 ms without the
   profiler. Its host times are therefore not used for the split.
2. **Host probe** (`probe.jsonl`), the numbers quoted below. A `sitecustomize` module
   (`scripts/qsa/hostprobe_sitecustomize.py`) wraps the QSA functions with `perf_counter`. It
   adds no syncs. For each hit step it logs the wall time of `execute_model` + `sample_tokens`,
   and the moment the GPU finishes the step's work, read from an event polled on a thread.
3. **Host probe with GPU events** (`probe-events.jsonl`). It also times `_run_qsa` and the
   indexer, and records CUDA events around the QSA op. The event records add about 2 ms to
   every arm.

Each pass has 14 hit requests and 14 hit steps per arm (rep 0 excluded).

**The hit step is host-bound.** The GPU finishes 0.2 ms after the host returns from
`execute_model`, in every arm. The profiled step launches 30.5-31.1 ms of kernels inside a
76-87 ms unprofiled step. TTFT minus step time is 14.6-15.3 ms in every round except one: in
round 4 of the events pass, one hit request took 116 ms. So the TTFT difference sits in the hit
prefill step. **Measured**.

**GPU kernels of the ten QSA layers** (profiled hit step; the two rounds per arm):

| arm | attention + gather kernels, ms | launches in step |
|---|---|---|
| off | 4.10 / 4.06 (Triton split-K 4.06 / 4.03) | 6,447 |
| gather | 3.88 / 3.93 (gather 1.59 / 1.64, AITER 2.26 / 2.26) | 6,607 |
| perhead | 4.37 / 4.48 | 6,767 |

The AITER route adds 16 launches per layer (32 for perhead) and saves no GPU time at 592 query
rows. **Observed**.

**Host split** (`probe.jsonl`, ms per hit step over the ten layers; medians over 14 steps; each
row's median is taken on its own):

| component | gather | perhead |
|---|---|---|
| plan: `_aiter_prefill_layout` + `serves`, plus the AITER `qsa_sparse_prefill` wrapper (5 FlyDSL dispatches per call) | 0.47 + 1.64 = 2.11 | 0.47 + 3.08 = 3.55 (20 calls) |
| K/V gather: index build (H2D lengths, `repeat_interleave`, `cumsum`, indexing) and gather launches | 2.28 | 3.36 (inside `run`, with the per-head Q slices and output copies) |
| other host time in the QSA forward | 0.64 | 0.60 |
| minus the `off` QSA forward (Triton call 0.88 of it) | -1.52 | -1.52 |
| residual: step time outside the QSA forward, minus `off`'s | +2.22 | +5.13 |
| **sum = step delta** | **5.74** | **11.12** |
| hit TTFT delta (off 90.85 ms; gather 96.16; perhead 101.78) | 5.31 | 10.93 |
| sum / TTFT delta | 1.08 | 1.02 |

**Measured** (matched in time). The split sums to the TTFT delta within 10% in this pass.

In the events pass the step deltas are 4.46 and 7.82 ms, against TTFT deltas of 5.09 and 7.39 ms
(0.88 and 1.06). Gather misses 10% there, and the one 116 ms hit request in round 4 is the cause:
the step medians of that round are not affected. **Measured**. The three QSA-op components
repeat within 0.3 ms between the two passes. The QSA forward explains 55-74% of the TTFT delta,
depending on arm and pass.

**Residual.** Step time outside the QSA forward grows with the AITER route in both passes and
in every round: by 1.0-2.2 ms for gather and 2.4-5.1 ms for perhead. In the events pass, the probe's GC
callback recorded no collections in any hit step. In the events pass, the GPU span of the QSA op
(indexer + attention, from its first queued work to its last) grows by 1.35 ms for gather and
2.48 ms for perhead. That is close to the residual's growth in the same pass (1.17 and 2.36 ms).
A host wait outside the op on GPU work queued behind it would produce this; launch-queue back-pressure is one candidate. That is **Inferred**. No sync inside the forward was found in the trace;
the step's `item()` calls are all in metadata build, before the forward. **Not established**:
where the host waits.

**What this answers.** F30 left two candidates open: the AITER host plan and the gather of the
cached prefix. Both cost host time: about 2 ms of plan and 2.3 ms of index build and gather
launches per step for gather. The gather's GPU time (1.6 ms) is offset by the faster kernel.
**Measured**. Two directions follow from the split, and neither has been tried:
- keep short-query prefill rows on Triton with a query-token threshold;
- build the gather index once per step instead of once per layer. The block table and lengths
  are the same in all ten layers.

**Not established**: whether either recovers the delta.

## Limitations

- One GPU model (MI300X), one image build, one session per table.
- **Upstream overlap.** vllm#67036 (open, conflicting) wires AITER's sparse prefill at the same
  vLLM call site for gfx950 only, reading strided K/V through aiter#7556 (open, gfx950 only).
  A separate gfx942 vLLM pull request would duplicate that call site. The route taken instead is
  AITER-side: tune the gfx942 kernel for 304 CUs and make strided K/V legal on gfx942. Removing
  the gather in vLLM also needs pool rows that are not 4-aligned (see above).
- The 304-CU sweep and the strided microbenchmark use synthetic selections on one GPU. The `cand_a`
  calibration was not served end to end.
- All microbenchmark inputs and selections are synthetic. The real-model checks are GSM8K-50
  (one seed, no thinking) and the probe logs.
- The gate's end-to-end check covers decode at 32K only; prefill-heavy and long-decode mixes were
  not run.
- The stock-image scorer rows substitute AITER's top-k for vLLM's; the native-top-k rows replace
  them for quoting.

## Routing on vLLM main, 2026-12-08

**Recommendation: don't open a separate gfx942 vLLM pull request now.** The vLLM side of the route already exists, for gfx950 only, in
[vllm#67036](https://github.com/vllm-project/vllm/pull/67036). It also designs away the F48 host cost.

The gfx942 gain is blocked in AITER instead:
- the paged K/V reader is gfx950-only and unmerged;
- that reader cannot read the served Qwen4 cache.

Do the AITER work first. Then propose that #67036's architecture gate defer to AITER. A comment draft for that goes to the lead and is not posted. A
second call site in a competing gfx942 pull request would duplicate #67036 and still need the gather that F48 measured.
Desk check, no GPU run. Labels: **Observed** (source and pull request state, read 2026-12-08).

**State of the two pull requests.**
- [vllm#67036](https://github.com/vllm-project/vllm/pull/67036) (head `e847c1bc3`):
  - Open, not a draft, mergeable after a rebase on 2026-12-07. No human review yet; it says review required.
  - It sends QSA prefill chunks of at least 768 rows (`FLYDSL_PREFILL_MIN_ROWS`) to AITER's FlyDSL op.
  - The gate is `rocm_aiter_ops.is_qsa_sparse_prefill_available() and _on_gfx950()`.
  - Availability needs `VLLM_ROCM_USE_AITER=1` and the aiter#7556 names: `qsa_paged_kv_pool`, `qsa_paged_kv_slots`,
    `qsa_sparse_prefill_problem` and the warmup.
  - Whether a call runs is AITER's answer (`qsa_sparse_prefill_problem`). A declined step runs the Triton kernel; there is
    no gather fallback.
- [ROCm/aiter#7556](https://github.com/ROCm/aiter/pull/7556) (head `206e4190b`): open. Last commit 2026-11-23. No approving
  review; a bot comment says it is waiting on the author.
- AITER `main` at `f3f7f029a` (2026-12-07) has `qsa_sparse_prefill`, but none of the #7556 helpers. So #67036's path
  is a no-op on every released AITER and on `main` until #7556 merges.

**Can gfx942 join instead of competing?** On the vLLM side, yes: it is one line. vLLM's own code leaves the operand
rules to AITER, so the `_on_gfx950()` term could become "AITER accepts". On the AITER side, two things are missing:
1. #7556's gfx950-only rule for strided K/V. It ran on gfx942 once lifted
   ([304-CU calibration and strided K/V](#304-cu-calibration-and-strided-kv-aiter-side)).
2. Pool pages whose row count is not a multiple of four. The served cache's per-head block stride is 11,050 rows,
   2 mod 4, so `qsa_paged_kv_pool` refuses it.

With only the vLLM gate lifted, every gfx942 step would be declined and stay on Triton. That is no loss, and no gain.
Whether the same refusal hits this model on gfx950 has not been checked here: #67036 was measured on a different
checkpoint. **Not established**.

Order of work:
- aiter#9419 (304-CU calibration) and aiter#9384 (head-major HK>1) speed up the kernel once it is reached;
- then an unaligned-pool change and the gfx942 strided rule, AITER-side, after #7556 lands;
- then the gate comment on #67036.

Nothing is pushed to #67036 or #7556, which are other authors' branches; coordination is by comment drafts only.

**Is F48's host cost fixable in vLLM?** Mostly yes, and #67036 already does the vLLM part. Four pieces:
- *Plan and launch cost on short chunks.* The 768-row threshold keeps a prefix hit like F48's (592 recomputed rows) on
  Triton, which is the "query-token threshold" F48 proposed. Whether 768 is the right cut on gfx942 is untested; F30's
  microbenchmark gain begins well above it. **Inferred**.
- *Per-layer index build.* #67036 builds the layout once per step from host lengths in the metadata builder, with no
  device sync. It caches the slot table per step and block table across the ten layers. F48's other proposal is
  therefore built in. **Observed** (source).
- *The gather itself.* #67036 has no gather; it relies on the strided pool. On gfx942 that needs the unaligned-pool
  change above. **Observed**.
- *Remaining cost.* The FlyDSL wrapper's own plan, about 164 µs per call in F48 (5 dispatches), sits in AITER. vLLM cannot
  remove it, because QSA prefill runs eagerly (splitting op) and is not graph-captured.

**Our task #18 branch.** It lives in the build directory `vllm-qsa-prefill`, branch
`research/qsa-gfx942-flydsl-prefill`, and is uncommitted:
- a call site in `amd/qsa.py` (+95/-8);
- `amd/ops/qsa_aiter_prefill.py`: per-request gather of packed K/V, then the stock gfx942 `qsa_sparse_prefill`, with
  `MAX_CONTEXT_TOKENS` 131,072;
- a unit test.

Its diff applies cleanly to vLLM `main` at `cc5391ef58` (2026-12-08). No commit since its base `2e609948d8` touches
the QSA files. **Observed**. As a pull request it has three problems:
- it competes with #67036 for the same call site;
- its gate does not check `VLLM_ROCM_USE_AITER`, against vLLM's convention for AITER routes;
- it keeps the gather and the per-layer index build that F48 measured as the prefix-hit cost.

It stays parked as a fallback if #67036 stalls. It is the only route that works on today's released AITER (0.1.29),
because it uses only the stock `qsa_sparse_prefill`.

**Does the recipe default reach the path once routed?** Through #67036, yes, but only with a new enough AITER. The
ROCm recipe sets `VLLM_ROCM_USE_AITER=1`, which is the gate's first condition. The image's AITER 0.1.29.post1 and AITER
`main` lack #7556's helpers, so today the gate is false on every shipped build, gfx950 included. **Observed**.

The #18 branch would run under the recipe today, because it needs only the stock op. It would also run with AITER off,
which reviewers object to (see the vllm#72433 lesson).
