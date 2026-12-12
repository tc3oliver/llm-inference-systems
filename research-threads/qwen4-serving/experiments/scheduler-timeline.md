# Scheduler timeline: where serving wall time goes

Written 2026-12-12. Build: upstream `main` at `5872dbca` plus #5998 (`base-next`) plus an env-gated step trace
(`OMLX_STEP_TRACE`, branch `exp/step-trace`, one commit, no scheduling change). One run per scenario, seed 1,
`max_concurrent_requests` 8, deployed memory settings, Qwen4-35B-A3B oQ4e with MTP. Traces:
`results/raw/traces/`; table by `scripts/trace_table.py`.

The trace wraps each step's phases with wall-clock timers: pre (async-remove drain, memory checks), prefill
(admission plus chunk advances), decode (`next_generated`, MTP draft/verify/rollback included), post (response
processing, cleanup). Idle is the gap between working steps. Batch-cache `extend`/`filter`/`extract`/`merge`
calls are counted with the bytes of the bank they touch.

## Cost table (Measured; seconds and share of traced wall time)

| Scenario | wall | prefill | decode | pre+post+other | idle |
|---|---|---|---|---|---|
| 4K x 8 | 35.4 s | 24.5 (69%) | 9.3 (26%) | 0.3 (1%) | 1.4 (4%) |
| 32K x 4 | 90.1 | 84.5 (94%) | 3.7 (4%) | 0.4 (0.5%) | 1.6 (2%) |
| 128K + 3 x 8K | 106.9 | 100.5 (94%) | 4.9 (5%) | 0.2 (0.2%) | 1.3 (1%) |
| 4 shared-prefix agents + 4 short | 90.7 | 72.1 (79%) | 13.9 (15%) | 0.5 (0.6%) | 4.2 (5%) |
| sustained mixed, 4 workers, 180 s | 188.2 | 143.6 (76%) | 41.7 (22%) | 1.1 (0.6%) | 1.7 (1%) |

Prefill is one request at a time, so it is serial work. Aggregate output tok/s (generated tokens over wall) is
therefore set by prefill: short-4k aggregate is 55-62 tok/s at every concurrency from 1 to 32 in the baseline
sweep, while decode alone scales to about 200 tok/s at 4-6 rows (trace, steps without prefill: 112, 147, 201,
186, 226, 180 tok/s at 1-6 rows). Even an infinitely fast decode would raise the aggregate by 1/(1 - decode share):
1.35x for 4K x 8, 1.18x for the agents, 1.28x for sustained, 1.05x for 128K + 3 x 8K (Derived upper bounds).

## The four candidate costs

- **Prefill blocking decode (Measured).** While any row decodes, the prefill step that runs is 0.5-0.66 s (the
  chunk), against about 25 ms per decode step. Rows sat blocked for 62% (4K x 8), 63% (32K), 81% (128K mix), 78%
  (agents) and 74% (sustained) of the row-seconds they were alive. This is the TPOT loss: p50 TPOT is 0.040-0.087
  s at mc 8 against 0.007 s at mc 1 in the baseline. It costs latency, not aggregate throughput: the prefill would
  occupy the GPU for the same time in any order. One agent-run prefill step took 7.5 s with decode rows waiting.
- **Scheduler switch cost (Measured).** pre + post + other is 0.2-1% of wall. Not a bottleneck.
- **Batch rebuild copies (Derived bound).** Step-level call time is near zero because MLX is lazy; the cost lands
  in the following eval. Bytes touched over a whole run (counting the wrapped and inner class once is half the
  listed figure) are at most 39 GB (agents) and 98 GB (sustained) over 90 and 188 s; at an assumed 400 GB/s
  read+write that is under 0.5 s, below 0.3% of wall. Copy cost is not a bottleneck in these scenarios.
- **MTP rollback and sync (Measured from the server's per-sequence timing).** The `cache` field is 0.2-0.4 ms per
  MTP cycle against 10-16 ms of backbone: 2-3% of decode, under 1% of wall. By context: 0.2 ms (4K), 0.3 ms
  (32K and 128K mix), 0.4 ms (agents, 16-20K). The growth is slight at these contexts; the open issue #5952 concerns
  500K and longer, which was not run.

Idle is 1-5% of wall, nearly all in gaps over 50 ms between working steps (arrival gaps and client think time in
the agent scenario), not per-step handoff (263 gaps under 50 ms sum to 0.1 s).

## Overhead of the trace (Measured, one pair)

short-4k x 8 with the trace off: 59.4 tok/s, TTFT p50 14.44 s; trace on: 59.3 tok/s, 14.44 s. A second traced
run of the same scenario gave 54.9 tok/s; run-to-run spread is as large as any trace effect, so overhead is not
distinguishable from noise here.

## Reading

Not established: why the aggregate in other sweeps falls with concurrency (a 44.7 to 24.6 tok/s drop was quoted
to me; it is not in these traces, whose short-4k aggregate is flat), and how rollback behaves at 500K context.

What the timeline supports: serving at mc 8 is prefill-bound. The levers are prefill work (prefix reuse, fewer
recomputed tokens, prefill speed) and the chunk policy between prefill and decode, which trades TPOT against TTFT
of queued requests at equal aggregate. No copy, rollback or scheduler-switch fix has an upper bound above 1% of
wall in the five scenarios, so none was built.

## Admission change, matched result (sched-tight pair)

Ceiling 46 GB, hot cache 4 GB, mc 4, 128K + 3 x 8K, seed 1: base-next 7.2 tok/s (rerun, same pressure window as
the arm under test) and 6.0 (first run, earlier pressure) against base-next plus the change 7.0 tok/s; TTFT p50
100.8, 104.4 and 100.8 s. No request failed in any arm and the deferral log line was not reached (the line was
added after these runs). The change did not engage and shows no gain; the earlier +17% was the pressure
difference. Not established: any benefit under a ceiling tight enough to reject or kill the baseline.
