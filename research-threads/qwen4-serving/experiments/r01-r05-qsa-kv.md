# R01 / R05: quantized QSA KV cache and a fused gather-dequantize kernel on M4 Max

**Status (2026-12-12): closed as a negative for serving. The kernel works and is faster than the unfused quantized path in isolation; no end-to-end memory or latency gain from quantized QSA KV was found on this model.**

## Question

Qwen4's 10 QSA layers keep full-length K/V plus float indexer keys. Does storing K/V as affine 8- or 4-bit (upstream
jundot/omlx#6015, open at the time of writing) save memory that matters when several long requests are resident, and does a
fused Metal gather+dequantize kernel (the non-NAX counterpart of the idea in #6079, also open) remove the decode cost
of dequantizing the selected rows? M4 Max has no NAX, so the NAX Q8 prefill kernel of #6079 does not apply; only the portable
parts do. #6015 and #6079 overlap and conflict; this work uses #6015 plus one new kernel, never both.

## What was built

On upstream `main` at `5872dbca`: #6015 cherry-picked (two commits) and one commit adding `gather_dequant_kv` in `qsa_fast.py`.
One Metal launch gathers the selected token rows of quantized K and V and writes dequantized `(B, H, S, 256)` arrays; it reads the
cache through its real strides (a sliced view of the grown buffer, no copy), supports 4/8 bits, group size 64, bf16/f16, and
falls back to the portable path otherwise. Used by the batch-one gathered decode and the batched/verify decode that previously
did `take_along_axis` + `mx.dequantize`. The prefill-width 3-D gather is not covered. `OMLX_QSA_GATHER_DEQUANT=0` disables it for A/B.
Tests: output equals gather-then-`mx.dequantize` exactly (bits 4/8, batch 1/3, bf16/f16, sliced views); the #6015 suites still pass
(245 passed, 8 skipped). A unit test is not a measurement.

## Results

### Per-layer decode attention, isolated (Measured, microbenchmark, random K/V, 10 layers per call, 200 interleaved iterations)

Script `scripts/qsa_decode_microbench.py`. Medians, ms for ten layers:

| cache tokens | bf16 | affine8 unfused | affine4 unfused | affine8 fused | affine4 fused |
|---|---|---|---|---|---|
| 32,768 | 1.03 | 1.53 | 1.39 | 0.86 | 0.85 |
| 131,072 | 1.83 | 2.49 | 2.35 | 1.52 | 1.48 |

Unfused quantized decode costs 0.5 to 0.7 ms per token more than bf16 (Derived: about 5 to 7% of a ~10 ms token). The fused
kernel removes that and is below bf16 (smaller rows to read). Relative error of the attention output against bf16 on random
data: 0.011 (8-bit), 0.13 (4-bit); random data says nothing about real quality. Not graded here: the isolated gain could not be
shown end to end (below).

### Served, one and four concurrent 32K requests (Measured, n=2 per arm, MTP off, loopback server)

Runner `benchmarks/bench-run.sh`, scenario `qsa-32k` (about 31.5K prompt tokens, 256 output), arm order reversed between repeats.
Raw: `results/raw/qsa-c-*-mtpoff-r{1,2}.jsonl`. `a8unf` = affine8 with the fused kernel off, `a8fus`/`a4fus` = fused on.
Every quantized arm logs `converted 9/40 cache layers` (skip-last), so the setting engaged.

| arm | c1 decode tok/s (r1, r2) | c1 TTFT s | c4 last-request TTFT s | c4 mean TPOT s | peak footprint GB c1 / c4 |
|---|---|---|---|---|---|
| bf16 | 99.8, 101.6 | 37.2, 37.6 | 148.6, 150.6 | 0.025, 0.043 | 43.3 / 47.2 |
| affine8 unfused | 98.6, 101.3 | 40.3, 40.2 | 167.8, 166.2 | 0.052, 0.058 | 45.5 / 47.7 |
| affine8 fused | 102.5, 104.2 | 42.1, 40.1 | 183.3, 161.8 | 0.068, 0.058 | 44.5 / 47.6 |
| affine4 fused | 101.2, 102.9 | 37.8, 37.3 | 149.7, 146.5 | 0.049, 0.054 | 43.8 / 45.9 |

- c1 decode: fused affine8 is 3 to 4% above unfused and 2.5% above bf16 in both repeats; the repeats move by 1.5 to 2% on their own, so
  this is **suggestive, not resolved** at n=2.
- c4 (staggered prefills overlap other requests' decode, so per-request TPOT mixes in prefill interference; read it as "no arm
  is faster than bf16", not as a decode rate): quantized arms are equal or slower, affine8 last-request TTFT 8 to 24% worse than bf16
  (affine4 equal). The cause is not isolated. **Inferred**: dequantizing for prefill; **Not established**.
- Memory: peak footprint is 43 to 48 GB in every arm. Only affine4 at c4 sits lower (45.9 against 47.2 GB, about the 1.3 GB the
  class-level estimate predicts for four 32K requests); affine8 shows nothing. One repeat of that is 45.8, so affine4 may save about
  1.3 GB at c4 while affine8 does not, but footprint is peak-over-run and swap state differed (below). **Not established** as a saving.
- Swap in use during runs ranged 17.6 to 32.1 GB between arms and repeats (per-run in the raw `summary` rows), so absolute timing and
  footprint differences of a few percent are not separable from machine state.

### Quality (Measured, n small; MTP off)

`scripts/qsa_quality.py`, `scripts/qsa_quality_grade.py`, `results/raw/qsa-quality.jsonl` (hashes and logprobs only).
- Needle in a haystack, about 30K tokens, 8 depths: bf16 8/8, affine8 8/8, affine4 8/8.
- 6 greedy 160-token traces, top-10 logprobs, compared on positions up to and including the first divergence from bf16:
  affine8 first divergence at token index 9, 18, 1, 17, 9, 1; affine4 at 1, 18, 1, 23, 1, 18. Top-1 agreement over the shared positions 0.90 (affine8,
  61 positions) and 0.91 (affine4, 68); mean top-10 KL against bf16 0.045 (affine8) and 0.062 (affine4). These are over very few
  positions and include the diverging position itself, so they overstate disagreement; there is **no bf16-against-bf16 control**, so run-to-run
  nondeterminism is not separated from quantization. Consistent with the earlier finding that greedy output departs within 15 tokens
  (`../qwen4-compression/kv-quant-engaged.md`). Indexer top-k overlap was not measured; the indexer keys stay in float, so selection can only
  change through earlier layers' perturbed activations (**Inferred**).

## Why the memory case is weak (Derived)

The memory-sizing work in this thread measured KV plus the QSA indexer plus GDN state at about 20 KB per token (about 2.6 GiB at 128K).
Per QSA layer K/V is 2 KiB per token in bf16; across the nine converted layers 8-bit saves about 40% and 4-bit about 60% of that part, and the
float indexer keys and the ten-layer skip-last layer remain. At 32K that is 0.3 to 0.45 GB per request, 1.3 GB at four requests: under
3% of a 47 GB peak, the same order as the swap-driven run-to-run spread. Only 128K-class contexts with several resident requests approach a
gigabyte per request, and that case was not run (it exceeds what 64 GB holds beside 35 GB of weights).

## Decision

- Do not adopt quantized QSA KV for serving on this machine: no demonstrated memory gain, c4 prefill/TTFT equal or worse, quality departs early
  (uncontrolled).
- The fused kernel is a real, exact (bit-equal) improvement over #6015's unfused gather-dequantize in isolation and about 3% at c1 decode
  (n=2, suggestive). If #6015 lands, the kernel is a candidate follow-up to it, in the runtime fork; it is not a serving win by itself.
  Worktree branch `exp/m4-qsa-kernel` holds it (commit "fuse gather and dequantize ...").
- R05 (NVFP4 KV, compact indexer) was not built: the premise (KV memory dominates) is not supported at this model's KV size per token.

## Not done

MTP-on arms (row-exact verify gather is still unfused 3-D path); 64K and 128K contexts; quality with a bf16 repeat control; NAX paths
(no hardware).
