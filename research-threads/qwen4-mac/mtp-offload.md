# Does MTP depth 1 keep its gain with the PLE table on SSD?

Written 2026-12-05, before any run of this experiment.

## Question

The release cards' quick start recommends `qwen4_ple_ssd_offload: true` together with `mtp_enabled: true,
mtp_fixed_depth: 1`. The two were timed apart, never together. Offload alone decoded 7% to 8% slower on
oQ4h-hc8 (`data/raw/ple-oq4h-hc8.jsonl`) and MTP alone decoded faster on code and prose
(`data/raw/mtp-oq4h-hc8.jsonl`). Draft and verify steps each look up the table, so the offload cost could
multiply with MTP rather than add to it. This run times the combination.

## Arms

oQ4h-hc8, one server build, thinking off, 256 output tokens, warm prefix cache, c1, code and prose prompts of 1K
and 8K tokens (`config/08-mtp-offload.yaml`), three repeats per cell.

- **res-off**: table resident, MTP off.
- **res-mtp1**: table resident, `mtp_fixed_depth: 1`.
- **ssd-off**: table on SSD, MTP off.
- **ssd-mtp1**: table on SSD, `mtp_fixed_depth: 1`.

One block per round; the arm order reverses on the second round so no arm always runs first or last.

## Primary metric

Median `decode_tps` per cell, over the three repeats. The quantity read is the ratio of ratios

    R = (ssd-mtp1 / ssd-off) / (res-mtp1 / res-off)

per kind and prompt length: the MTP speedup with offload on, relative to the MTP speedup with the table
resident.

## Reading the result

- **Validity first.** A cell counts only if `reasoning_tokens` is 0 on every row and, for the MTP arms,
  `mtp.accept_rate` is populated. A cell that fails is reported as invalid, not as a ratio.
- R of 0.95 or higher: offload does not erode the MTP gain. The cards' combined recommendation stands.
- R of 0.90 or lower: offload erodes it. The cards state the combined number next to each alone.
- Between: report all four medians and make no claim about an interaction; three repeats cannot separate it.
- Separately, if `ssd-mtp1` decodes slower than `res-off` in any cell, the cards say so for that kind and length.

Peak resident memory (`peak_rss_gb`) is recorded and reported as a lower bound, not read as a result here.

## Result (2026-12-05)

Data: `data/raw/mtp-offload-oq4h-hc8.jsonl`, 48 rows (12 per arm), oMLX 46a31ded, oQ4h-hc8, 256 output tokens and
`reasoning_tokens` 0 on every row, `accept_rate` populated on every MTP row, three rounds with the arm order
reversed in round 1. Graded by `scripts/grade/mtp_offload.py` (Measured; the arms alternate within every round).

| Cell | res-off | res-mtp1 | ssd-off | ssd-mtp1 | R | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| code 1K | 99.5 | 133.5 | 93.0 | 129.0 | 1.034 | stands |
| code 8K | 94.1 | 127.2 | 86.9 | 123.3 | 1.050 | stands |
| prose 1K | 99.4 | 117.1 | 93.0 | 113.8 | 1.039 | stands |
| prose 8K | 95.2 | 108.2 | 87.9 | 105.5 | 1.055 | stands |

Median decode tok/s of three. R is at or above 0.95 in all four cells, so by the rule offload does not erode the
MTP gain, and the cards' combined recommendation stands. `ssd-mtp1` is not slower than `res-off` in any cell
(1.11 to 1.31 times faster). Re-grading without round 0 gives R of 1.032, 1.041, 1.042 and 1.053, with the same
reading in every cell.

Pooled acceptance is identical with the table resident and on SSD, as it should be for greedy decoding: code
0.798 (1K) and 0.821 (8K), prose 0.671 and 0.660.

R above 1 means the MTP speedup was a little larger with offload on, not smaller (Derived): the offload cost is
6.4% to 7.7% without MTP and 2.5% to 3.4% with it. The run does not explain why (Not established); MTP verifies
several tokens per step, so a step's fixed offload cost may be spread over more tokens, but nothing here isolates
that. Three repeats cannot separate an R of 1.03 from 1.00; the claim is only that the gain is not eroded.

Peak resident memory (sampled, a lower bound): about 32 GB with the table resident and about 21 GB with it on SSD,
with MTP adding about 0.2 GB. The four round-0 `res-off` rows show about 2.8 GB, the same unexplained low
sample noted for `ple-oq4h-hc8.jsonl`; they are not quoted.

Not established: that this holds on oQ3.5h-hc8 or other lengths, under memory pressure (`ple-memory-pressure.md`
tests that for MTP off), or at concurrency above 1.
