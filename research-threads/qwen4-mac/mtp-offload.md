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
