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

## Changes

**2026-12-05, after the build, before any KL score.** The byte-identity check failed:
2,044 non-table tensors match, 951 differ in content with identical shapes and
dtypes (Observed). Either oQe's rounding refinement, which runs forward passes that
read the table, drifted with the table's precision, or the build is not
deterministic; this run cannot tell which. The rebuilt arm therefore changes more
than the table. A third arm isolates it: **oQ4h-hc8-t8x**, the published oQ4h-hc8
with only the n-gram table tensors (and their config entries) taken from the 8-bit
build. Both are scored. The reading rule above applies to **t8x**; t8 is reported
beside it as the size of the build drift.

## Result

Recorded 2026-12-05. Sources: `data/quality/kl-oq4h-hc8.jsonl`, `kl-oq4h-hc8-t8x.jsonl`,
`kl-oq4h-hc8-t8.jsonl`; same 32,704 positions and BF16 reference.

| arm | all | code | prose | tool_json | wikitext |
|---|---|---|---|---|---|
| oQ4h-hc8, 4-bit table | 0.0282 | 0.0073 | 0.0207 | 0.0120 | 0.0728 |
| t8x, 8-bit table transplanted | 0.0273 | 0.0066 | 0.0213 | 0.0104 | 0.0709 |
| t8, rebuilt with 8-bit table | 0.0274 | 0.0071 | 0.0207 | 0.0102 | 0.0716 |

- **Measured.** Doubling the table's precision with every other byte fixed (t8x) lowers
  mean KL by 3.2% and raises it on prose. That is inside the "within 10%" reading: the
  4-bit table is not where oQ4h-hc8's remaining KL comes from.
- **Measured.** The rebuild (t8) lands within 0.0001 of t8x overall but differs per
  category by up to 0.0006 (prose) and 0.0007 (wikitext), the same order as the table
  effect itself. Build drift is not negligible next to an effect this small.
- **Not established.** That the 3.2% is real rather than estimator noise: the KL tool
  reports no interval, and no repeat of one arm was scored.
- **Not established.** That an 8-bit table is better than oQ4e in every category,
  although t8x's numbers happen to sit below oQ4e's in all four; that was not the
  question asked, and the margin on code (0.0066 vs 0.0070) is of the size above.

No 8-bit-table variant is released.
