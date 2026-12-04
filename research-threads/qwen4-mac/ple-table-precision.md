# Does the n-gram table's precision move quality?

Written 2026-12-05, before the 8-bit-table checkpoint was built or scored.

## Question

The Qwen4 n-gram embedding table is 20.48B of the checkpoint's 56.82B logical weights.
oQ quantizes it outside the bit budget, at `max(level bits, 4)`-bit affine, group 32,
which is 11.9 GiB at 4-bit (Derived, `release/make_card.py` storage table). With
`qwen4_ple_ssd_offload` on, the table is read from SSD and costs no resident memory, so
its precision costs disk and, with the table resident, memory. If raising it lowers KL,
that is fidelity bought without touching the offload-mode memory budget.

## Arms

- **oQ4h-hc8** (published): table 4-bit, group 32.
- **oQ4h-hc8-t8**: identical recipe and imatrix cache, table 8-bit, group 32, by
  overriding oQ's `_offload_table_bits` in the build wrapper. Nothing else in the plan
  depends on the table bits (the table is outside the budget), so every other tensor is
  expected to be byte-identical; that is checked, not assumed.

Same KL corpus and BF16 reference as `data/quality/kl-*.jsonl`.

## Reading the result

- Mean KL at least 10% below oQ4h-hc8's (0.0282) and lower in every category: table
  precision matters at 4-bit, and an 8-bit-table variant is worth its disk.
- Within 10%: the 4-bit table is not where the remaining KL comes from; the gap to BF16
  lives in the budgeted weights.
- Higher: report it; that would point at noise in the KL estimate or a build difference.

Speed and memory are not part of this question. If the variant were ever released, its
resident-mode memory and its offload-mode read cost would need their own measurement.
