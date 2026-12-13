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
- #6376 is a correctness fix: a `KeyError`, and wrong pads after a same-size row swap. It changes no throughput.

## Stability and qualification

**I, 2 h mixed load at 4 workers:**
- 1225 requests, 0 failed, 0 engine errors.
- Footprint slope −0.46 GB/h, median swap-in 0.55 MB/s.
- System swap peaked at 24 GB, and memory pressure reached level 2 (**Observed**). Whether that pressure comes from the server or from other processes on the machine was not separated.

**The production build of `7850ee55`, on a separate port:**
- 11/11 checks: OpenAI and Anthropic chat and streaming, tool calling on both, MTP, prefix cache, determinism, image input.
- A 90 s smoke test.
- It now serves production. The previous release stays on disk as the rollback. Its source, environment, settings and
  model files were checked for completeness; switching back to it has **not** been executed.

## 4 against 8 concurrent requests

`results/raw/mcsweepN-mc{1,2,4,8}-o*.jsonl`: the new upstream base without jundot/omlx#6377, MTP on, one run per value (1 ran twice, with the same rounded result)
(**Measured**, n = 1).

| `max_concurrent_requests` | sustained-mixed SLO / goodput tok/s | agent-shared (16 requests) SLO / goodput tok/s |
|---|---|---|
| 1 | 0.02 / 0.8 | 0.06 / 2.7 |
| 2 | 0.04 / 2.0 | 0.31 / 10.2 |
| 4 | 0.93 / 34.9 | 0.31 / 7.3 |
| 8 | 0.93 / 35.0 | 0.50 / 12.9 |

The step that matters is 2 to 4. Between 4 and 8, sustained traffic does not differ; agent-shared favors 8 (goodput
12.9 against 7.3 tok/s, and the short requests behind four agents waited 8.7 s against 39.6 s at p50 for a first token),
in a single run. Peak footprint is within 0.6 GB between the two.

**Production was lowered from 8 to 4 on 2026-12-13**, to favor resource use and stability on a machine with other work.
The before/after tables above were measured at 8. Lower system swap at 4 is not established: the 2 h stability run was
only made at 8.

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
| jundot/omlx#6376 | stale decode pads after a batch row change | open, CI green |
| jundot/omlx#6377 | wait for an in-flight prefill of the same prompt head | open, CI green |
| jundot/omlx#6382 | let fixed-depth batches park MTP | closed by us |

## Not established

- **Effective concurrency.** On short-4k it is 2 for every arm. The settings change improves sustained mixed traffic, not the short-4k burst at 4–8.
- **Workload coverage.** The workloads are generated, not captured sessions; only the shapes match (`benchmarks/scenarios.yaml`).
- **8 over 4.** An extra service benefit of 8 concurrent requests over 4 is not established (table above).
- **Long-term behaviour.** The production swap and pressure behaviour over days is not yet observed.
