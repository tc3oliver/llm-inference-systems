# Matched baselines: production base vs base-next vs base-next-rollback, mc sweep, MTP on/off

Written 2026-12-12. Evidence labels follow EVIDENCE.md. Data: `results/raw/ab-mc8-*.jsonl`, `mcsweepN-*.jsonl`,
`mtpab-*.jsonl` (provenance and row counts in `results/raw/README.md`); tables are produced by
`benchmarks/ab_table.py` and `benchmarks/summarize.py`. Machine and software: `environment.md`.

## Design

- Arms: **P** production base (upstream `546aa681` + #5998), **N** base-next (upstream `5872dbca` + #5998), **R**
  base-next-rollback (N + #6364 + #6341). `scheduler.max_concurrent_requests=8` for all three (production deploys 1).
- 3 rounds, one fresh server per arm per round, arm order P N R / R N P / P N R. Within a round all arms get the
  same seed and so the same prompts; rounds differ in seed. Each round ran 8 steps in one server session.
- Cells are medians over the 3 rounds with [min-max]. n=3 is enough to see a large effect and not enough for a
  small one; ranges that overlap are not a difference.
- Other jobs shared the GPU lock but not the GPU at the same time. Host swap was already 10-27 GB in use throughout;
  the "swap-affected" column counts rounds where swap use or the swap counters moved by 0.5 GB or more during the
  step (counters exist only in runs after the swap change; older rounds use swap use only). It marks a round as not
  clean; it does not say the server caused the movement.

## A/B result (mc=8, 3 rounds)

| step | arm | SLO attainment | aggregate output tok/s | worst-class TTFT p95 s | peak footprint GB | swap-affected rounds | failed |
|---|---|---|---|---|---|---|---|
| short-4k:1 | P / N / R | 1 / 1 / 1 | 58.1 / 57.9 / 57.4 | 2.45 / 2.45 / 2.49 | 34.7 | 0/3 each | 0 |
| short-4k:4 | P / N / R | 0 [0-.5] / .5 [0-.5] / 0 [0-.5] | 59.7 / 57.5 / 63.4 | 10.3 / 11.1 / 10.3 | 37.1-37.5 | 0/3 | 0 |
| short-4k:8 | P / N / R | .25 / .25 / 0 | 61.0 / 58.6 / 59.0 | 26.0 / 26.0 / 24.6 | 39.6-40.0 | 1, 3, 1 of 3 | 0 |
| api-1k:4 | P / N / R | 1 / 1 / .75 [0-1] | 126 / 114 / 0 [0-115] | 3.12 / 3.12 / 2.59 | 36.9-37.6 | 0/3 | 0 / 0 / **4** |
| agent-shared | P / N / R | .5 / .5 / .5 | 23.8 / 27.1 / 26.2 | agent 54.0 / 52.5 / 53.2 | 43.4-44.3 | 3/3 each | 0 |
| ctx-32k:1 | P / N / R | 1 / 1 / 1 | 4.93 / 4.92 / 4.92 | 20.1 | 39.8-39.9 | 0, 1, 1 of 3 | 0 |
| ctx-32k:4 | P / N / R | 0 / 0 / 0 | 4.69 / 4.72 / 4.59 | 86.4 / 85.6 / 85.9 | 45.8-46.5 | 3/3 each | 0 |
| mix-128k+3x8k | P / N / R | .25 / .25 / .25 | 7.56 / 7.08 / 7.10 | long 106 / 105 / 104 | 47.5 | 3/3 each | 0 |

**Measured (matched, n=3):**
- P and N are indistinguishable on every step: all medians sit inside each other's ranges. Single-request decode
  (TPOT 0.0076-0.0077 s at short-4k:1) and 32K prefill (20.1 s TTFT) are equal. The extra upstream commits in N
  (#6199 fused batched GDN verify, #6170, #6244) show no throughput effect in these scenarios.
- R, the rollback fixes, differs from N only by failing: on `api-1k:4` (four simultaneous 1K prompts) the server
  raised `KeyError` in the left-padded attention row concat (`Error in batch generation step`, engine loop error) in
  2 of 3 rounds (R-r1 and R-r2; R-r3 ran clean). Clients get HTTP 200 with a truncated stream and no usage. P and N had 0
  such errors in 3 rounds each. Round 1's R failure was recorded as `ok` by the load generator version then in use
  (the check for a missing `usage` was added afterwards); the server log shows it, and the summary's `n_failed` for it is 0.
  Reproduction is with debug-f (#105).
- No arm gets 32K or 128K requests to the SLO under concurrency: ctx-32k:4 attains 0 in all arms (TTFT p95 about 86 s).

**Not established:** whether N or R differ from P by less than the round-to-round range (about 5-10 percent on
aggregate tok/s); behaviour above c=8 or with `max_concurrent_requests` other than 8; that R's failure needs the
mixed 1K shapes of this scenario rather than another batch shape.

## max_concurrent_requests sweep on N (order 1, 2, 4, 8, 1; single pass, seed 1)

| mc | agent-shared SLO / agg tok/s / TPOT p95 | sustained-mixed SLO / agg tok/s / TPOT p95 | footprint GB |
|---|---|---|---|
| 1 (first) | 0.06 / 44.7 / 0.008 | 0.02 / 36.6 / 0.008 | 37.3 / 42.7 |
| 2 | 0.31 / 32.4 / 0.050 | 0.04 / 36.7 / 0.043 | 38.5 / 43.5 |
| 4 | 0.31 / 23.6 / 0.097 | 0.93 / 37.4 / 0.092 | 41.0 / 44.1 |
| 8 | 0.50 / 24.6 / 0.093 | 0.93 / 37.7 / 0.091 | 41.6 / 43.6 |
| 1 (repeat) | 0.06 / 44.2 / 0.008 | 0.02 / 35.8 / 0.011 | 37.1 / 42.4 |

Measured: the repeat at mc=1 reproduces the first within 1 tok/s on agent-shared, so there is no visible drift over
the sequence. Raising mc from 1 to 4 turns sustained-mixed from failing the SLO (0.02) to passing it (0.93) and
leaves aggregate tok/s unchanged (36-38); mc=8 adds nothing over 4 there. On agent-shared mc=1 has the highest aggregate throughput
(44.7 vs 24.6 at mc=8) because requests run one at a time and prefix reuse among the agents is complete, while the SLO
attainment is the lowest (queue wait). That is a trade between aggregate tok/s and tail latency, and the SLO weights
latency. The mc=1 sustained-mixed repeat moved swap by +4.8 GB (flagged); its numbers did not change. The agent-shared
SLO attainment is a fraction of 16 requests (one request is 0.06). mc=8 is the setting used for the A/B above and the MTP arm below.

## MTP on vs off on N at mc=8 (order M F F M, 2 rounds, seeds 1 and 2)

| step | MTP on: SLO / agg tok/s / TPOT p95 | MTP off: SLO / agg tok/s / TPOT p95 |
|---|---|---|
| agent-shared | .44 / 26.1 / 0.088 (agent) | .50 / 27.4 / 0.089 |
| sustained-mixed | .94 / 36.7 / 0.081 | .96 / 40.4 / 0.076 |
| short-4k:4 | .25 / 61.9 / 0.029 | .25 / 66.4 / 0.029 |
| api-1k:4 | 1 / 122 / 0.021 | 1 / 137 / 0.018 |

Measured (n=2 per arm): with 4 or more concurrent requests, MTP off gives 5-12 percent higher aggregate output tok/s
(sustained-mixed 40.4 vs 36.7, api-1k:4 137 vs 122, short-4k:4 66.4 vs 61.9), and a lower peak footprint (40.5 vs 42.6 GB on agent-shared, 42.9 vs 44.5 on sustained-mixed). Ranges do not overlap on sustained-mixed and
api-1k:4 and overlap on the other two. It does not change the SLO attainments. Pooled acceptance with MTP on is 0.58-0.69.
This says nothing about single-stream latency, where MTP is the known gain (TPOT 0.0076 s at c=1 with MTP on; MTP-off
single stream was not measured here). Not established: the mechanism; c=1-2 behaviour; other depths.

## Limits shared by all results

Runs are 1-3 rounds on one machine with a busy swap; the SLO (3 s + uncached prompt tokens / 1000 s TTFT, 0.15 s TPOT)
is a choice; 4K-class scenarios are prefill-bound (about 1.2K prompt tok/s), so aggregate tok/s there reflects prefill.
