# Can the n-gram (PLE) table and the vision tower give back size cheaply?

Written 2026-12-05, before any lower-bit table was built or scored.

## Question

The size adapter (`tools/optkit`, Observed) puts the PLE n-gram table at 12.82 GB of
oQ4h-hc8's 35.18 GB (36.4%) and the vision tower at 0.89 GB, 16-bit. The table is a
per-row lookup, so its bit width should touch compute very little. Does a lower-bit
table (and an 8-bit vision tower) cut 3-5 GB while the mean KL against the BF16
reference stays well below the same-size pure quantization, oQ3.5h-hc8 (31.82 GB)?

## Arithmetic first (Derived)

The table is 20.50B parameters. "5.0 bits/param" in the adapter table is a 4-bit table
plus group-32 scales and biases (2 x 16 bits per 32 weights = 1 bit/param); the
published oQ4h-hc8 table is therefore already 4-bit, not 5-bit.

| table bits | bits/param stored | table GB | saving vs published |
|---|---|---|---|
| 4 (published) | 5.0 | 12.82 | 0 |
| 3 | 4.0 | 10.25 | 2.56 |
| 2 | 3.0 | 7.69 | 5.13 |

So a 3-bit table alone cannot reach the 3 GB the question asks for; 2-bit can. Vision at
8-bit saves at most 0.45 GB. A 2-bit arm is added so the stated window is testable.

## Arms

All arms equal the published oQ4h-hc8 in every non-table tensor (byte-identical, checked),
group 32, affine, the table quantized by `mx.quantize` from the BF16 source. This is the
"transplant" design of `research-threads/qwen4-mac/ple-table-precision.md`: a rebuild
drifted other tensors there, so no arm is rebuilt.

- **base**: oQ4h-hc8 as published (4-bit table). It is also the "PLE4" arm; no new file.
- **PLE3**, **PLE2**: table at 3 and 2 bits.
- **control**: oQ3.5h-hc8 as published.
- **vision8**: size only. Vision weights never enter the text-only KL corpus, so a text
  KL cannot score them, and oQ never quantizes the vision tower (the loader path for a
  quantized tower is untested). Reported as Derived arithmetic, not a measured quality
  claim; no vision-quality claim is made.

Reproduction check before scoring: requantizing the table to 4 bits from the BF16 source
must reproduce the published table's bytes. If it does not, the method differs from oQ's
and the arms are not comparable to base.

## Measurements

- KL, top-1 vs BF16: `tools/quant_kl`, same 32,704 positions and reference as
  `research-threads/qwen4-mac/data/quality/`. base and control reuse the recorded rows.
- Size: `tools/optkit` stored bytes.
- Decode and prefill: the compare runner, base vs the arm that passes the KL rule,
  alternated in time (a pair matched in time); run only if an arm passes.

## Reading the result

- **Dominates the control**: arm size at or below oQ3.5h-hc8 (31.82 GB) and mean KL below
  oQ3.5h-hc8's. That is the answer to "within the gap".
- **Cheap**: mean KL within 0.0035 of base (10% of the 0.0282-to-0.063 gap) and a size
  saving of at least 2.5 GB.
- The KL tool reports no interval. The earlier table study moved 0.0009 between two
  nominally equivalent builds, so differences under about 0.001 are not read.
- A table-bit saving that misses both readings is reported as a negative result for the
  table; it does not say anything about PLE-aware budgets in general.
