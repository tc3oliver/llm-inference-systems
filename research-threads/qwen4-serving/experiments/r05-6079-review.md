# R05: what to reuse from #6079 and the NVFP4 branch on an M4 Max (source review)

Written 2026-12-12. Read-only: nothing was built or run, no GPU used. Sources: jundot/omlx#6079 (open) and the author's
experimental branch `exp/qwen4-qsa-nvfp4-fp8-indexer` in their fork, both read at the commits current on that date. Every
number below that is not marked Derived is the author's own claim on their own hardware (M5 Max 128 GB; one section on an
M4 Max 36 GB) and is **not reproduced here**.

## 1. #6079, part by part

| Part | Hardware dependence | Portable to M4 non-NAX | Overlaps |
|---|---|---|---|
| `BatchQSAQuantizedKVCache` / `QSAQuantizedKVCache` completion: merge, extend, filter, extract, trim, packed INT8 | none (MLX and Python) | yes | #6015 also adds quantized QSA batch caches; the two conflict in six files |
| Packed INT8 SSD blocks: 8 tensors per layer, signature `qsa_q8_packed_v1`, handlers and registry | none | yes | same files as #6015's handlers |
| Memory accounting for quantized QSA (1.0625 B/element K/V, raw indexer keys kept at 2 B) in scheduler and monitor | none | yes | `memory_monitor.py`/`scheduler.py` conflicts with #6015 |
| One-pass strided gather+dequantize (`_gather_dequant_q8_kv_rows`, `mx.fast.metal_kernel`) | generic Metal | yes | qsa-c's `gather_dequant_kv` does the same for affine 4/8 bit (branch `exp/m4-qsa-kernel`) |
| Fused SDPA fallback replacing unfused quantized SDPA for <= 2K dense/verify | none | yes | |
| Opening the gathered prefill/decode/verify routes to quantized caches | none | yes | |
| `qsa_nax.py` on-chip Q8 NAX prefill kernel | **M5 tensor units** (the PR targets `applegpu_g17s`) | **no** | |
| Setting plumbing (`qwen4_qsa_kv_bits`, admin, engine pool) | none | yes, but #6079 says it will drop this knob for #6015's `turboquant_kv_scheme` | |

Reading: #6079's M4-usable content is everything except the NAX kernel. Its author says it will rebase onto #6015 once #6015
lands, so the order is #6015 first. The gather+dequantize idea is already built independently for affine formats by qsa-c.

## 2. The NVFP4 branch: is the format real?

**Observed in the source:** yes, it is MLX's own `nvfp4` quantization mode, not a variant of affine int4. The writer
`quantize_nvfp4_qat` packs E2M1 nibbles (eight per `uint32`) with one E4M3FN scale byte per 16 values, clamped to
`[2^-9, 448]`, no global scale and no bias, and its docstring says the output is compatible with
`mx.dequantize(..., group_size=16, bits=4, mode="nvfp4")`. It falls back to `mx.quantize(x, group_size=16, bits=4,
mode="nvfp4")` when Metal is unavailable. The author states bit-exact agreement with the vLLM Qwen4 reference writer
(0 of N mismatches); that comparison was not repeated here. Affine int4 has a per-group scale and bias; this has neither
bias nor a floating group scale outside E4M3, so it is not interchangeable with qsa-c's affine4.

**Why it matters (Inferred from the model card text quoted in the branch README, not verified here):** Qwen4-35B-A3B is
described as trained with quantization-aware training for a native NVFP4 KV cache and an FP8 QSA indexer. If so, NVFP4 is the
format the model expects, which would explain why the author reports near-zero logit drift (mean KL 0.00001, top-1 100% over
4,096 tokens plus 64 teacher-forced steps, on one model) while qsa-c measured mean top-10 KL 0.045 (affine8) and 0.062
(affine4) on this machine with 6 traces. Those two figures use different protocols and cannot be compared as measured
quantities. **Not established:** that NVFP4 is better than affine on this checkpoint; it needs a matched logit comparison.

Contents of the branch beyond #6079: NVFP4 K/V write kernel, NAX NVFP4 prefill and a fused 2-pass NVFP4 decode, a compact FP8
E4M3FN indexer (4-token pooled blocks plus a 16-token raw tail), a 5-tensor SSD prefix block format
(`qsa_nvfp4_fp8idx_v1`), a native top-k path above 128K, a memory-monitor fix that honors a per-token byte override, and, for
non-NAX GPUs, a native `simdgroup_matrix` (Steel) NVFP4 prefill kernel and a Steel FP8 indexer path. It is 30 files, +8.8K
lines, stacked on #6079 and on an older upstream base, so it carries #6079's conflicts with #6015 and #6364 (see
`upstream-audit.md`). The Steel kernel is C++ and needs the native-kernel build; that build works in the base-next venv
(`experiments/base-next.md`).

## 3. Cost on M4, as claimed

Author's M4 Max 36 GB figures, single QSA layer (Steel path against BF16): prefill `Lq=2048` 31.4 ms against 33.3 ms at 32K and
42.0 against 45.8 ms at 128K (5.7 to 8.3% faster), decode `Lq=1` 0.219 against 0.289 ms at 32K and 0.265 against 0.406 ms at
128K (1.32x and 1.53x), MTP verify `Lq=4` 1.2 to 1.25x. End to end on that machine: 32K cold prefill 1,250 tok/s, 256Ki cold
1,033 tok/s, warm SSD hit at 262K tokens served in 2.5 s. The same README shows M5 Max end-to-end prefill 4 to 4.3% slower than
INT8 at 36K to 72K and 4.3% faster above 128K; the M5 quantization overhead is therefore not zero. Its M4 numbers come from a
checkpoint of a different size (the 4-bit MLX conversion), and no M4 Max 64 GB run is in it. Treat all of it as claims to
reproduce on this machine; our prefill is compute-bound at about 1.4K tok/s (`r12-prefill-throughput.md`), so a 5% kernel gain
on the 10 QSA layers' share of prefill is below what this machine's measurement noise can show.

## 4. What is it worth here (capacity)

Per token, ten QSA layers (the author's byte counts; the BF16 figure matches the memory work in this thread, K/V 2 KiB per layer
plus indexer keys):

| format | bytes per token | 32K request | 128K request | 8 x 64K resident |
|---|---|---|---|---|
| BF16 K/V + float indexer | 23,720 | 0.72 GiB | 2.9 GiB | 11.6 GiB |
| INT8 (#6079) | 14,120 | 0.43 GiB | 1.7 GiB | 6.9 GiB |
| NVFP4 + FP8 indexer | 6,080 | 0.19 GiB | 0.74 GiB | 3.0 GiB |

(Derived: bytes per token times tokens.) qsa-c measured peak footprints of 43 to 48 GB in every arm at one and four 32K
requests (`r01-r05-qsa-kv.md`), well under the 53 GB guard, so at that scale none of this memory is the binding constraint, and
affine formats showed no end-to-end gain. NVFP4's extra savings come from the indexer (kept in float by affine) and the 4-bit
width; the capacity case exists only for long resident contexts: roughly 128K and above, or many concurrent 64K sessions. It
also shrinks SSD prefix blocks (the author reports 42% fewer bytes on disk than INT8), which matters for the 100 GB cache cap
and for restore time, not for decode.

## 5. Ranked reuse list

1. **Land #6015 first, then take only #6079's non-NAX residue** (packed SSD blocks, memory accounting, gather route opening).
   Low effort, no new kernels, hardware independent. Benefit is bounded by affine's measured end-to-end result: little at <= 32K.
2. **NVFP4 + FP8 indexer branch, as a reproduction target, not a merge.** It is the only candidate with a native-format argument
   for quality and the largest per-token cut (3.9x against BF16). Next step: a matched KL and needle comparison against BF16 and
   affine4 on this checkpoint and this machine, then a 128K to 256K resident-capacity test. Cost: it needs #6079 plus its own
   conflict resolution in `language.py`; do not merge it ahead of the rollback fix.
3. **Compact FP8 indexer alone**, if NVFP4 K/V is rejected: it removes the float indexer-key bank, which affine cannot.
4. **Native top-k above 128K and wider grouped verify (<= 16 rows)**: independent of the KV format; useful only for 128K+
   decode with MTP/DFlash.
5. **NAX kernels (`qsa_nax.py`, NAX NVFP4):** not for M4.

## 6. Not established

Anything about speed or quality on this machine; whether the NVFP4 gain is real on the oQ4e checkpoint (the author used oQ8e and
a 4-bit MLX conversion); whether the 6,080 B/token figure survives MTP's extra QSA layer and the GDN state in a live server;
the license position of the QAT recipe (the branch and oMLX are Apache-2.0; the model card terms were not re-read here).
