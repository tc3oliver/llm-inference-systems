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

## Result

Recorded 2026-12-05. Sources: `data/quality/kl-oq4h-hc8-ple3.jsonl`, `kl-oq4h-hc8-ple2.jsonl`,
and the qwen4-mac rows `kl-oq4h-hc8.jsonl`, `kl-oq3.5h-hc8.jsonl`. Sizes: `tools/optkit`.

| arm | stored GB | mean KL | top-1 | p99 KL |
|---|---|---|---|---|
| oQ4h-hc8 (4-bit table) | 35.18 | 0.0282 | 0.8749 | 0.369 |
| PLE3 | 32.62 | 0.0325 | 0.8683 | 0.409 |
| PLE2 | 30.06 | 0.0423 | 0.8624 | 0.583 |
| oQ3.5h-hc8 (control) | 31.82 | 0.0630 | 0.8268 | 0.780 |

- **Measured.** PLE2 is smaller than the control (30.06 vs 31.82 GB) with mean KL 0.0423
  against 0.0630 and top-1 0.8624 against 0.8268. It meets the "dominates the control"
  reading: 1.8 GB smaller and lower KL on this corpus. It is a text-KL result; no
  task-level score, decode or prefill measurement was taken for it.
- **Measured.** PLE3 saves 2.56 GB for +0.0043 KL (+15%). The "cheap" reading allowed
  +0.0035, so PLE3 misses by 0.0008, which is under the 0.001 level this note said it
  would not read. Verdict on the predeclared rule: missed; direction of the miss is not
  distinguishable from noise. PLE3 is 32.62 GB, larger than the control, so it cannot
  meet the dominance reading.
- **Measured.** Cost is not linear in table bits: 4 to 3 bits costs +0.0043, 3 to 2 bits
  costs +0.0098. The cost lands unevenly: tool_json KL goes from 0.0120 (base) to 0.0152
  to 0.0273, and wikitext from 0.0728 to 0.0832 to 0.1070, while code and prose move
  less in absolute terms.
- **Not established.** That PLE2 beats the control on tasks, long context, or
  generation quality: only top-64 text KL was measured. A 2-bit table shifts p99 KL
  from 0.37 to 0.58, so tail behaviour needs its own check before any claim.
- **Not established.** Whether a mixed-precision table (for example, 2-bit for some
  layers or shards) does better; one uniform bit width per arm was tried.
- **Not established.** Decode and prefill effects. The table is a row lookup, but no
  speed pair was run here; with the table resident or on SSD offload it may differ.
- Vision at 8-bit stays a size-only arm (at most 0.45 GB, Derived); no quality claim.
