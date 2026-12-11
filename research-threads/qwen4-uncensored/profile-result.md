# Profile result: block latency map and step-prediction check

Recorded 2026-12-11 against [`profile-plan.md`](profile-plan.md). Labels follow [`EVIDENCE.md`](../../EVIDENCE.md). The residual gap
question of that plan (why oQ4h-hc8 decodes slower than oQ4e) was **not** run: the work was redirected to the kernel latency map
for the mixed-precision search and closed there. Nothing below explains the gap.

## What was run

- `scripts/profile_blockmap.py` on unmodified oMLX v0.8.5, rows in `data/profile-blockmap-v085.jsonl` (140): the latency of one MoE
  block by routed-expert format, at 1 row (decode) and 2 to 4 rows (verify windows of MTP depth 1 to 3), and of the `lm_head`.
  A block is built from random weights in the format under test and run through the runtime's own router, gate/up fusion and
  routed-decode patches; every row engaged the fused plan, the fused output equals the composed output, and the host graph build is
  under half the step. The first version ran eagerly and was host-bound at one row (about 76 us per block against 45 us
  compiled), so it was discarded and the run repeated with `mx.compile`.
- `scripts/profile_step.py`, rows in `data/profile-step-v085.jsonl` (40): the whole real decode step at 1,024 tokens of context, with
  and without the MoE blocks, on our oQ4e, on `oQ4e-d5g32`, and on oQ4e with the `lm_head` or the gate/up projections requantized in
  memory (values are the dequantized ones, only the format changes).

## Results

**Measured.** Block latency deltas per decode step (40 layers) against 4-bit group 64, decode / depth-2 verify (3 rows), in ms:
expert gate/up 5g64 +0.21 / +0.51, 4g32 +0.07 / +0.25, 4g128 -0.05 / -0.10, 8g64 +0.66 / +1.91; expert down 5g64 +0.02 / +0.30,
8g64 +0.25 / +1.08; `lm_head` 6-bit to 8-bit +0.25 ms and 6-bit to 4-bit -0.26 ms per call (one call per step). A verify window of
three rows costs about three times a decode block (133 against 45 us at 4g64). The full table is in the data file. Base rows vary
by up to 6% between chains, so deltas under about 0.05 ms per decode step are inside the noise.

**Measured.** The in-process step of our oQ4e is 8.52 ms (median of 5 rounds, spread 0.04 ms), the served decode step of the same
checkpoint at MTP off is 1000 / 117.2 = 8.53 ms (`data/decide-speed.jsonl`, different harness), so the step is the served step
within the check's 5%.

**Derived.** Prediction against measurement, decode step, difference to our oQ4e in ms:

| arm | predicted from the map | measured in process |
|---|---|---|
| `lm_head` 6 to 8 bits | +0.25 | +0.31 |
| gate/up 4g64 to 5g64, all layers | +0.21 | +0.24 |
| `oQ4e-d5g32` (down 5g64, gate/up 4g32 in 30 layers) | +0.08 | +0.19 |

The largest miss is 0.11 ms, 1.3% of the step, under the 2% line set for iterating. The served difference between the two builds
at MTP off is about +0.22 ms per step (117.2 to 114.2 tok/s). Per-part deltas under about 0.05 ms are not resolved by the map, which
is where `oQ4e-d5g32` sits.

## Not established

- The residual oQ4h-hc8 gap after #5998, and every hypothesis H1 to H6 of the plan: no trace or kernel timing of the oQh path was
  taken. The Metal System Trace on a toy script showed GPU intervals per encoder with no kernel names, so it would not have
  separated kernels from launches either.
- The depth-2 verify predictions were not checked against a full-model step: `profile_step.py` times one-token decode only.
- That block latencies from random weights equal those of trained weights. The in-process step prediction supports it for the three
  arms above, within the stated misses.
- Whether the eager one-row MoE block is limited by the host (76 us eager against 45 us compiled in the prototype run). That
  prototype's numbers are not kept; it is a lead for the residual gap, not a finding.
