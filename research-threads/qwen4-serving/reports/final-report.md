# Final report: Qwen4-35B-A3B multi-tenant serving on a 64 GB M4 Max

Closed 2026-12-13. One M4 Max (64 GB), oMLX, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` at revision `1818a053`,
MTP fixed depth 2.

## Finding

Effective multi-tenant capacity was limited by a serving setting, not a kernel. The deployed server ran one request at a
time (`max_concurrent_requests` 1), and prefill is serial and compute-bound (about 1.4K tok/s). Every other request
therefore waited for the whole previous request.

Raising concurrency to 8 lifts SLO attainment on sustained mixed traffic from 0.04 to 0.91 (**Measured**). One code
change, waiting for an in-flight prefill of the same prompt head (jundot/omlx#6377), adds to that on agent workloads
(**Measured**).

Once requests run concurrently, prefill takes 69–94% of wall time (**Measured**, `experiments/scheduler-timeline.md`).
Aggregate output throughput stays near 55–64 tok/s at every concurrency, although batched decode alone scales from 82 to
304 tok/s at 1 to 8 rows (**Measured**, `experiments/decode-batch-profile.md`).

## Arms

All four arms used the same model files and revision, seeds, workload generator and metric definitions. The preflight
check recorded in `results/raw/qual.preflight.json` passed with no failures. Each arm ran 3 rounds in ABBA order.

| Arm | Tree | Settings |
|---|---|---|
| **P** (previous production) | upstream `546aa681` + #5998 | production |
| **N** | upstream `5872dbca` + #5998 | P's |
| **B** | N | `max_concurrent_requests` 8, `hot_cache_max_size` 4GB |
| **I** | B + #6376 + #6377 (`integration/m4-max-64gb` `7850ee55`) | B's |

Full table: `final-ab-table.txt`. Per-step P50/P95 and cache hit: `python3 benchmarks/final_report.py`.

## Results (medians of 3 rounds)

| | P | I |
|---|---|---|
| Single request, 4K: decode | 134 tok/s | 134 tok/s |
| Single request, 4K: TTFT p95 | 2.44 s | 2.44 s |
| sustained-mixed: SLO attainment | 0.04 | 0.91 |
| sustained-mixed: goodput | 1.4 tok/s | 33.5 tok/s |
| api-1k:4: goodput | 45 tok/s | 124 tok/s |
| api-1k:4: aggregate | 91 tok/s | 124 tok/s |
| api-1k:4: TTFT p95 | 6.6 s | 2.9 s |
| agent-tools: SLO attainment | 0.46 | 0.83 |
| agent-tools: goodput | 18.1 tok/s | 28.7 tok/s |
| Effective concurrency (short-4k, SLO ≥ 0.95) | 2 | 2 |
| Peak footprint, all steps | 35–49 GB | 35–47 GB |
| Correctness checklist (11 checks) | 11/11 | 11/11 |

Prefix-cache hit (cached / prompt tokens) is 0.81 on agent-tools for P, N and I, and 0.76 for B. In agent-tools,
#6377 shows as turn-0 reuse: the second agent of each tenant caches 8192 tokens, against 0 without it. Every other
scenario has no shared prefix by construction.

## Where the gain comes from

**Upstream version, P → N.** Every step is within noise (**Measured**).

**Settings, N → B.**
- Sustained-mixed SLO rises from 0.02 to 0.95.
- api-1k:4 goodput rises 2.69×.
- agent-tools goodput rises 1.41×.

The price of `max_concurrent_requests` 8 (**Measured**):
- **TPOT p95** rises from about 9 ms to 50–100 ms when 4–8 requests run together. It stays under the 150 ms SLO; the closest is the short class in mix-128k+3x8k, at 94–95 ms (102 ms in the worst round).
- **Per-request decode** falls from about 134 to 16–19 tok/s at 8 concurrent requests.
- **agent-tools aggregate** falls 0.74×.
- **ctx-32k:4** misses the SLO in every round: 0 of 4 requests, against 1 of 4 when serial.

A single request alone is unchanged.

**Hot cache.** The cap moved from 8 to 4 GB, and measured use peaks at 3.97–4.00 GB.
- Peak footprint does not fall by the 4 GB the cap change suggests, and the change is not uniform. Going from N to B, it falls about 2.3 GB on api-1k:4 and about 0.5 GB on sustained-mixed, but rises on agent-tools (39.3 → 42.9 GB) and ctx-32k:4 (45.4 → 46.6 GB). **Inferred:** concurrency 8 holds more live KV at once; no control isolated it.
- An offline replay of the agent traces found LRU better than 2Q and TinyLFU, with a working set of about 1.2 GB (`experiments/r07-r11-memory.md`).

**Code, B → I.**
- agent-tools aggregate rises 1.15× and TTFT p95 falls to 0.66× (35.2 → 23.1 s).
- Every other step is within noise.
- Standalone pair for #6377 on its final commit, `results/raw/fin2-*`, 2 runs per arm:
  - uncached agent tokens fall from 80.5K to 64.1K;
  - agent TTFT p95 falls from 24.7 to 19.0 s;
  - goodput rises from 15.4 to 22.0 tok/s.
- On 16K prompts with no shared head, nothing changes, and the new code did not engage.
- #6376 is a correctness fix: a `KeyError`, and wrong pads after a same-size row swap. It changes no throughput. The `KeyError` needs jundot/omlx#6364, which the production base does not carry; see `experiments/rollback-keyerror.md`.

## Stability and qualification

**I, 2 h mixed load at 4 workers:**
- 1225 requests, 0 failed, 0 engine errors.
- Footprint slope −0.46 GB/h, median swap-in 0.55 MB/s.
- System swap peaked at 24 GB, and memory pressure reached level 2 (**Observed**). Whether that pressure comes from the server or from other processes on the machine was not separated.

**The production build of `7850ee55`, on a separate port:**
- 11/11 checks: OpenAI and Anthropic chat and streaming, tool calling on both, MTP, prefix cache, determinism, image input.
- A 90 s smoke test.
- It now serves production. The previous release was checked for completeness but switching back to it was **not**
  executed, and it was removed from the machine later the same day: there is no on-disk rollback.

## Choosing 2, 4 or 8 concurrent requests

`results/raw/mcf-mc{2,4,8}-r{1,2,3}.jsonl`: the release build (`7850ee55`) with only `max_concurrent_requests`
changed. 3 rounds per value in a rotated order (4 8 2, 2 4 8, 8 2 4), a fresh server with an empty prefix cache for each
value and round, one prompt seed per round shared by the values. `benchmarks/mc_final.sh` runs it and
`python3 benchmarks/mc_table.py --spread` prints every metric with its range. Figures are medians of 3 rounds
(**Measured**). No request failed.

`sustained-mixed` here runs 8 clients, not the 4 of the tables above, so its SLO and goodput are not comparable with them.

**Service**

| Scenario, metric | 2 | 4 | 8 |
|---|---|---|---|
| sustained-mixed: SLO attainment | 0.04 | 0.06 | 0.29 |
| sustained-mixed: goodput tok/s | 1.6 | 2.2 | 10.9 |
| sustained-mixed: aggregate tok/s | 38.3 | 37.5 | 38.0 |
| sustained-mixed, 2K requests: TTFT p50 / p95 s | 30.0 / 32.0 | 18.5 / 24.1 | 4.5 / 7.8 |
| sustained-mixed, 8K requests: TTFT p50 / p95 s | 31.3 / 33.1 | 25.8 / 29.2 | 32.2 / 49.2 |
| agent-shared: SLO attainment / goodput tok/s | 0.31 / 14.0 | 0.50 / 20.6 | 0.50 / 21.3 |
| agent-shared, short requests: TTFT p95 s | 25.5 | 13.8 | 7.2 |
| agent-shared, agent turns: TTFT p50 s | 10.3 | 2.5 | 3.6 |
| 8 x 32K: TTFT p50 / p95 s | 101 / 167 | 113 / 167 | 148 / 168 |
| 64K + 7 x 16K, 16K requests: TTFT p50 / p95 s | 86 / 120 | 85 / 118 | 70 / 90 |
| 64K + 7 x 16K, the 64K request: TTFT s | 63 | 102 | 124 |
| TPOT p95, worst scenario, ms | 75 | 92 | 105 |
| Decode per request p50, sustained-mixed, tok/s | 51 | 14 | 11 |
| Queue wait p95, sustained-mixed, s | 28.1 | 21.9 | 1.9 |
| Requests actually in flight, mean / max, sustained-mixed | 1.6 / 2 | 3.7 / 4 | 4.9 / 7 |

**Memory**, peaks as sustained-mixed / agent-shared / 8 x 32K / 64K + 7 x 16K

| Metric | 2 | 4 | 8 |
|---|---|---|---|
| MLX active, GB | 34.8 / 35.7 / 36.6 / 36.9 | 35.9 / 37.0 / 38.7 / 39.7 | 36.6 / 38.8 / 42.8 / 40.9 |
| Process footprint, GB | 42.3 / 42.5 / 45.0 / 45.0 | 43.2 / 44.3 / 47.1 / 47.6 | 44.0 / 45.9 / 48.8 / 48.2 |
| System free memory, minimum % | 30 / 30 / 24 / 26 | 27 / 26 / 17 / 17 | 22 / 17 / 10 / 16 |
| Kernel pressure level, highest in any round (1 normal, 2 warn) | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 2 | 1 / 1 / 2 / 2 |
| Memory guard: cache reclaim log lines, 3 rounds | 0 | 2 | 8 |

- The guard reached `soft` and never `hard`. No prefill was throttled, stalled, requeued or rejected.
- At 8 x 32K and 8 concurrent requests the guard read `soft` in 174 of 1006 polls, swap-out was 2.6 MB/s (0 to 8.2
  across rounds) and the kernel reported `warn`.
- 8 x 32K peaks at 48.8 GB of footprint, below the 53 GB ceiling. The linear extrapolation of about 55 GB in
  `experiments/capacity-accounting.md` overstated it.

**What this says.**

- 8 serves short requests that arrive behind long ones much sooner, and on sustained mixed traffic with 8 clients it is
  the only value where most short requests meet the SLO (40 of 74, against 6 of 72 at 4).
- **The goodput gain is not a throughput gain.** Goodput counts only the output tokens of requests that met the SLO, so
  it rises when more requests meet it. Aggregate output throughput does not move (37.5 tok/s at 4, 38.0 at 8 on
  sustained-mixed): prefill is serial.
- The cost is paid by some longer requests sharing the batch: the 8K class's TTFT p95 (49 against 29 s), the median
  TTFT at 8 x 32K (148 against 113 s, with about the same p95) and the 64K request (124 against 102 s). Not all of
  them: the 16K requests next to it are served sooner at 8 (TTFT p95 90 against 118 s).
- At 8 x 32K it holds 1.7 GB more footprint than 4, and 4.1 GB more MLX memory.

**Production runs 8 since 2026-12-13.** It ran 4 for part of that day, on a single-run comparison whose
`sustained-mixed` had only 4 clients and so could not separate 4 from 8. These runs replaced it.

## Closed or deferred, with the reason

| Item | Outcome | Evidence |
|---|---|---|
| Batched MTP | `mtp_fixed_depth` bypasses the batch policy that parks MTP when it loses. The fix (jundot/omlx#6382) was closed: `mtp_adaptive_max_depth` already gives batch parking, the change broke the fixed-depth contract, and serving goodput did not separate the arms | `experiments/decode-batch-profile.md` |
| Adaptive MTP | Not built. The existing `BatchPolicy` already decides on acceptance, draft cost and verify cost | same |
| Admission change for padding | No difference in a matched rerun | `experiments/r02-r04-scheduler.md` |
| QSA KV quantization | No footprint or speed gain | `experiments/r01-r05-qsa-kv.md` |
| mmap PLE | 40–100% worse TTFT on real text; PLE stays resident | `experiments/r07-r11-memory.md` |
| Memory as the latency driver | Not the driver. TTFT was the same with 0.2–0.9 GB and with 12–16 GB of swap-in | `experiments/capacity-accounting.md` |
| NVFP4, ragged KV, SSD KV paging | Deferred this round | `roadmap.md` |

## Upstream

| PR | What | State |
|---|---|---|
| jundot/omlx#6376 | stale decode pads after a batch row change | open, CI green when written; later: closed 2026-12-14, not merged: the maintainer landed an equivalent fix (#6410, clears the stored pads on every layer at the start of each forward) and named us as co-author in the PR thread |
| jundot/omlx#6377 | wait for an in-flight prefill of the same prompt head | open, CI green when written; later: closed by us 2026-12-16: #6465 (the maintainer's, merged 2026-12-15) covers it; our workload was not re-run on it |
| jundot/omlx#6382 | let fixed-depth batches park MTP | closed by us |

## Not established

- **Effective concurrency.** On short-4k it is 2 for every arm. The settings change improves sustained mixed traffic, not the short-4k burst at 4–8.
- **Workload coverage.** The workloads are generated, not captured sessions; only the shapes match (`benchmarks/scenarios.yaml`).
- **8 over 4 for every request.** 8 helps short requests and the 16K class, and delays the 8K, 32K and 64K requests
  named above.
  Which matters more depends on the traffic.
- **Hours at 8 clients.** The 2 h stability run used 4 workers. A long run with 8 clients or long contexts was not made.
- **Isolation.** The machine was in normal desktop use during the runs, not dedicated to them.
- **Long-term behaviour.** The production swap and pressure behaviour over days is not yet observed.
