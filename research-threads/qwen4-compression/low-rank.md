# Do the GDN, attention, PLE and lm_head weights have a spectrum steep enough for low-rank factors to beat quantization?

**Status (2026-12-07): Closed 2026-12-06: no family has low-rank factors smaller than 3-bit quantization at equal weight-space error. Training-free error compensation is in [`error-compensation.md`](error-compensation.md) (killed).**

Written 2026-12-06 **after** the CPU stage ran; the stopping rule below comes from the task statement (T15) and was
fixed before the run, but this file was not committed before it. No GPU arm was built or run.

## Question and rule

For each tensor family, do rank-r factors stored at 4 bits take fewer bytes than the same tensor quantized to 3 bits,
at equal reconstruction error? Rule: an arm is predeclared only if some family says yes; otherwise this is the
negative outcome and nothing is built.

## Method (`tools/optkit/svd_spectrum.py`, BF16 reference, CPU)

Squared singular values from the eigenvalues of the smaller Gram matrix. Reconstruction error is relative squared
Frobenius error. Quantization is per-group min/max affine round-to-nearest (what `mx.quantize` does), group 64 along the
input axis for linear weights and 32 for the PLE table, plus 4 bytes of scale and bias per group. For each tensor and each of 8, 4, 3 and 2 bits:
the smallest rank whose truncation error does not exceed that quantization error, and the bytes of the two factors at
4 bits (group 64, shortened to the rank). Not covered: the factors' own quantization error, which is not added and
favours low rank, and activation-aware whitening (SVD-LLM, ASVD), which needs activation statistics from a GPU run.
Tensors: all 30 GDN layers (`in_proj_qkv`, `in_proj_z`, `out_proj`), all 10 full-attention layers (q, k, v, o),
`lm_head`, and 4 of the 128 PLE table shards of one layer (layer 1, shards 0 to 3).

## Result (Observed; `data/raw/low-rank/svd-bf16.jsonl`, 135 rows)

At the 3-bit error level (median relative squared error 0.04 to 0.07):

| family | median rank for equal error / full rank | factor bytes over 3-bit bytes (median; best layer) |
|---|---|---|
| GDN in_proj_qkv | 1547 / 2048 | 1.21; 1.08 |
| GDN in_proj_z | 1346 / 2048 | 1.27; 1.05 |
| GDN out_proj | 1489 / 2048 | 1.40; 1.14 |
| attention q | 1461 / 2048 | 1.15; 0.78 |
| attention k | 305 / 512 | 0.96; 0.70 |
| attention v | 382 / 512 | 1.20; 1.01 |
| attention o | 1402 / 2048 | 1.32; 1.24 |
| lm_head | 1839 / 2048 | 1.16 |
| PLE table (4 shards) | 124 / 128 | 1.21 |

The spectra are close to flat: reaching 99% of the energy needs a median of 1,780 to 1,915 of 2,048 ranks for the GDN
projections and 1,865 for attention q. (A few directions dominate, so the stable rank is small, 6 to 240, but the
tail carries the rest.) Quantization wins in every GDN, attention v and o, lm_head and PLE row. Across all tensors, the layers
where factors come in under 3-bit bytes are one attention q layer and six attention k layers, and the most they could save
is 2.1 MB in total, about 0.007% of the 31.8 GB control (Derived, with the factors' own quantization error ignored).

Two cells read the other way and are accounting artifacts, not wins. At the 8-bit error level the rank is full and the
4-bit factors are cheaper only because they are a 4-bit store compared with an 8-bit one: their own error would be at
least the 4-bit level (about 0.01), far above the 8-bit target. At the 2-bit level (relative error 0.15 to 0.39) factors
are cheaper in several families, but a tensor that lossy is not an operating point anyone would deploy.

## Outcome

No arm is predeclared. No family has low-rank factors smaller than the 3-bit quantization at equal weight-space error,
beyond a megabyte-scale sliver in attention k and one attention q layer, and including the factors' own quantization error
only makes the low-rank side worse. (Observed for the spectra, Derived for the bytes.)

## Not established

Whether an activation-whitened factorization (SVD-LLM, ASVD) would change this: weight-space energy is not output
error, and the whitening needs a calibration forward pass this stage did not run. Only 4 of 128 PLE shards of one layer were
read, so the table result is a sample. The same flat spectrum may not hold for the other PLE layers. KL and decode were not measured because nothing
was built.

## Addendum, 2026-12-06: byte share and the 3% rule (Derived from safetensors headers and the rows above; decoder-layer tensors only, the MTP head is excluded; attention includes the indexer, 0.304 GB in all)

Stored bytes of the published oQ4h-hc8 (35.18 GB), by tensor, from `tools.optkit.adapter` and the shard headers:

| class | tensor | MB | % of bytes |
|---|---|---:|---:|
| GDN (30 layers, 3.1% in all) | `in_proj_qkv` | 535 | 1.52 |
| | `in_proj_z` | 267 | 0.76 |
| | `out_proj` | 267 | 0.76 |
| lm_head | `lm_head` | 413 | 1.17 |
| attention (10 layers, 0.9% in all) | `q_proj` | 178 | 0.51 |
| | `o_proj` | 89 | 0.25 |
| | `k_proj`, `v_proj`, indexer (indexer 14) | 36 | 0.10 |
| shared expert (40 layers) | gate, up, down | 130 | 0.37 |

Size rule: a class under 3% of stored bytes cannot change the model's size by more than that share, so it is not worth
an arm **for size**. Only GDN reaches 3.1%, and its largest tensor is 1.52%. All candidates together are 5.5%, so even
halving them would save at most 2.7% of bytes. This rule is about size only. Decode time depends on what is read per
token, and the trunk is read for every token while only 8 experts are, so a small byte share does not by itself
say a trunk arm cannot speed up decode.

Verdict: low-rank factorization of these tensors is killed on the weight-space result in the table above, not on bytes.
"Break-even" here means the rank at which the two 4-bit factors cost as many bytes as the 3-bit quantization of the
same tensor; the "factor bytes over 3-bit bytes" column is above 1 for the median tensor of every family except
attention k (0.96), so the rank needed for equal error already sits above break-even. Separately, reaching 99% of the
energy needs a median of 1,780 to 1,915 of 2,048 ranks for the GDN projections (a different number from the 1,346 to
1,547 equal-error ranks in the table). Activation-whitened factorization was not run: weight-space energy is not output
error, so it is untested, and what it could save is bounded by about 2.3% of bytes (GDN `in_proj_qkv` and `out_proj`).
Structured pruning of the non-expert trunk is bounded by size the same way (attention is 0.9%); layer removal is
covered by `layer-skip.md`.
