# G4: what binds concurrency (capacity accounting)

Written 2026-12-12 from existing runs (no new GPU run: no result here would change a decision, see the last section).
Machine 64 GB M4 Max, production-equivalent build, resident PLE, MTP depth 2, concurrency cap 8, memory ceiling 53 GB.
Footprint is the server's phys footprint peak per run (`peak_footprint_gb`); sources `results/raw/ab-mc8-{P,N,R}-r{1,2,3}.jsonl`,
`baseline-mc8-sweep.jsonl`, `r07-*`.

## Per-session memory (Derived from peak footprint vs concurrency)

| step | peak footprint GB (c = sessions) | marginal per session |
|---|---|---|
| idle model, 1 x 4K | 34.7 (c1) | base |
| 4K x 4 / 8 / 16 / 32 | 37.0-37.6 / 39.9-40.4 / 41.2 / 43.7 | 0.8 GB for the first 8, then 0.15 GB each (c8 to c32) |
| 32K x 1 / 4 | 39.8-39.9 / 45.6-46.7 | 2.2 GB per extra 32K session (3 repeats, +-0.1) |
| 126K + 3 x 8K | 47.4-48.1 | n/a (one long session) |

- **Observed (memtrace, r07-r11-memory.md).** KV + QSA indexer + GDN state is about 20 KB per token: 0.65 GB at 32K,
  2.6 GB at 128K. So 32K KV is 0.65 of the 2.2 GB marginal; the rest, about 1.5 GB, is the prefill transient and
  allocator pool (1.1-1.4 GB peak over active per chunk), MTP priming (+0.5 GB at 109K), and the hot cache's copy of
  the thread. **Not decomposed**: the hot-cache and MTP shares were not separated by a controlled run, and nothing
  here measured padding or the per-component split at 8 sessions.
- The fixed block that dominates everything: weights 33 GB (PLE table 11.9 GB of it).

## What binds, per scenario

Measured later: 8 x 32K at `max_concurrent_requests` 8 peaked at 48.8 GB of footprint (`results/raw/mcf-mc8-r*`), below
what this extrapolation gives.

Max sessions under the 53 GB ceiling by linear extrapolation (Derived): 32K sessions: 39.9 + 2.2 (n-1) <= 53 gives
**n of about 7 resident**, about 12 with mmap PLE (-11.9 GB). 4K sessions: the ceiling is not reached by 32 sessions (43.7 GB).

| scenario | memory use at the tested level | SLO attainment | binding constraint |
|---|---|---|---|
| 4K x 4, x 8 | 37-40 GB | 0.5, 0.25 | compute: first-token and per-token latency, not memory |
| 32K x 4 | 46 GB | 0.0 | compute: 4 prefills at about 1.6K tok/s serialise (TTFT p50 48-58 s) |
| 128K + 3 x 8K | 47.5 GB | 0.25 | compute: the long prefill takes 72 s |
| mixed 64K + 7 x 16K | 47-49 GB | 0.0 | compute |

- **Measured.** Memory never binds in a tested scenario: the largest peak is 49 GB, below the ceiling, while SLO
  attainment is already at or near 0 from c4 at 32K. SLO-feasible concurrency at 32K is 1 to 2; memory allows about 7.
  The gap is 3 to 7x.
- **Inferred.** Memory starts to bind only past SLO-feasible concurrency, so a technique that raises sessions per GB
  (KV quantization, KV paging, mmap PLE) cannot raise SLO goodput on this machine and workload. It would matter for a
  workload that tolerates seconds-to-minutes first-token latency (batch), which was not tested.
- Swap: 15-20 GB was in use before any run, from other processes, and grew 3-5 GB at 4 x 32K and 8-13 GB at the
  mixed step on the resident arm. That is a cost of exceeding about 40 GB, not of the 53 GB ceiling.

## KV quantization as capacity

R01/R05 (`r01-r05-qsa-kv.md`) already measured affine8/affine4 (#6015 plus a fused gather) at c1 and c4 x 32K: affine4
saves about 1.3 GB at c4, affine8 nothing, TTFT equal or worse. With 0.65 GB of KV per 32K session, even a 4x KV
compression saves 0.5 GB per session, about 23% of the 2.2 GB marginal, but only where memory binds, and it does not bind at any SLO-feasible concurrency (above).
The path check holds: every quantized arm logged `converted 9/40 cache layers`. Quality (KL against a bf16-vs-bf16 control) was
not run. **Verdict: no capacity gain on this workload; closed, but a stable footprint gain is real if memory ever binds.**

## SSD KV paging (#6240, #6241) verdict from whole-session accounting

KV is 2.6 GB at 128K of a 47.5 GB peak (5%); the full 4-session 32K KV is 2.6 GB. Paging cannot free more than that
and adds decode-path complexity. #6240 (slab store) is an SSD prefix-cache speed question, not memory; no
prefix-restore bottleneck appeared in the agent step (TTFT p50 2-3 s). **Verdict: not worth developing for
capacity; revisit #6240 only if prefix restore shows up in a P95 profile.**

## PLE direct I/O / F_NOCACHE / row cache: cost model before code

Measured cost of the existing mmap path on real text: see r07-r11-memory.md (TTFT +40% to +100%, about 90 KB read per
prompt token for 1.3 KB of row data). Offline row-access trace (`scripts/ple_row_trace.py`, real zh, code and en text,
hash replicated from the runtime):

| text | rows cached for 8 MB / 80 MB | hit rate of that cache on held-out text | ceiling (any previously seen row) |
|---|---|---|---|
| zh | 10^5 / 10^6 | 25% / 34% | 34% |
| code | 10^5 / 10^6 | 40% / 52% | 52% |
| en | 10^5 / 10^6 | 22% / 31% | 31% |

Reading: trigram-head rows are mostly novel (14-42% reuse), so the miss rate stays 50-70% whatever the cache size, and
each miss still costs a 4-16 KiB SSD read. Direct I/O with F_NOCACHE would cut the 16 KiB read to the device minimum
(4 KiB at best) and stop page-cache pollution, a bounded bandwidth gain, not a fix for miss latency. Expected best
case: reads cut by the hit rate (about a third to a half) and bytes per miss cut up to 4x; the TTFT penalty would
shrink but not vanish, and the freed 11.9 GB has no capacity use (previous section). **Verdict: do not build.**
Limit: 200K-token samples; live traffic repeats more and was not measured.

## Why no new run

The decision in question, whether any memory-saving mechanism should be developed for capacity, is decided by the
existing data: memory is not the binding constraint at any SLO-feasible concurrency. A run of 1/4/8 x 32K with a
per-component split would refine the 1.5 GB "other" share but cannot move memory above compute as the constraint.
If the hot-cache share becomes interesting for another reason, the cheapest test is the same step at
`cache.hot_cache_max_size` 0 vs 8GB with footprint sampling.

## Footprint decomposition (added 2026-12-12; run `mem-decomp-res`)

One resident-PLE server (production-equivalent build, MTP depth 2, cap 8, hot cache 8 GB) with an env-gated tracer in the
scheduler (`OMLX_MEMTRACE`: per-chunk peak, a 1 s sampler of `mx.get_active_memory`, `get_cache_memory`, hot-cache bytes
from the SSD cache manager, running/prefilling counts, and per-cache-type bytes). Steps `r07-ctx32k-c4` then `r07-mix`.
Series: `results/processed/mem-decomp-res-memsamp.csv`; run record `results/raw/mem-decomp-res.jsonl`. One run; the
build under test is the production release plus the tracer only.

| component | size | class | evidence |
|---|---|---|---|
| weights incl. PLE table | 33.0 GB (PLE 11.9) | must-be-resident (PLE reclaimable only at the latency cost in r07-r11) | Observed: active right after load |
| hot prefix cache | 0.07 GB at start, 2.1 after 4 x 32K, 3.9 GB at the end of the mix (cap 8 GB) | **reclaimable and duplicated**: a RAM copy of every finished prompt's KV blocks, also written to SSD (write-through) | Observed (cache manager stats) |
| live KV + QSA indexer, per token | 21.7 KB (0.062 GB at 2,857 tokens) | must-be-resident while the request runs | Observed (cache `.state` bytes) |
| GDN recurrent state | 0.06 GB per session, constant | must-be-resident | Observed |
| prefill chunk transient + allocator pool | pool 0.4-4.1 GB (peaks right as prefills finish and chunks change width), chunk transient 1.1-1.4 GB | prefill-only, reclaimable by `clear_cache` | Observed |
| MTP prompt cache | +0.5 GB peak, +0.8 GB retained at 109K (single request, earlier run) | partly reclaimable (see #6169, -0.35 GB) | Measured, one run each |
| footprint not in MLX | about 2 GB (45.9 GB process footprint vs 43.7 GB MLX active + pool at the peak) | Python and host buffers | Derived |

At the mix peak (20:54:52 in the series): active 39.5 GB with 8 sessions prefilling and nothing decoding = 33.0 weights +
2.1 hot cache + 4.4 for the partial KV and state of eight sessions plus transients. In the earlier r07 runs the mix was the
eighth step on a long-lived server, so the hot cache had had time to fill toward its 8 GB cap: **Inferred** from the
48-49 GB footprints there against 45.9 GB here with the hot cache at 3.9 GB; the hot-cache size in those runs was not logged.

**Does memory pressure drive the high-concurrency regression? No (Measured).** Swap-in during this run was 0.16 GB
(32K x 4) and 0.86 GB (mix), against 1.3-5.3 and 12-16.5 GB in `r07-res-r1..3`, and first-token latency did not
move: 32K x 4 TTFT p50 54 and 56 s (code, zh) against 48-59; mix long-64K 101 s against 107-112, 16K en 74 against 77-82,
16K zh 43 against 45-63. SLO attainment is 0 in all of them. The regression is compute and scheduling. Caveat: this run
had two steps, not eight, so the hot cache and fragmentation were lower; free memory still fell to 8-14% at the mix peak.

**Reclaimable memory, in order of size:** the hot prefix cache (up to 8 GB at production settings, duplicated with SSD,
no reuse when prompts are unique), then the allocator pool (up to 4 GB transient), then PLE (11.9 GB, but 40-100% slower
first token). Concurrency-time copies such as `BatchKVCache.extend` (13.2 GB transient for a 7.6 GB result, sched-d)
were not traced here. KV compression: 21.7 KB per token is 0.65 GB per 32K session, and each finished session is also held
in the hot cache, so a 4x smaller KV would shrink both copies; it still only matters if memory binds, which it did not.
Next test that would change a decision: this step at `cache.hot_cache_max_size` 0 vs 8GB with footprint, to see whether the
hot cache buys anything on an agent workload and what dropping it frees.

## Correction and essentials (same run)

- **The hot prefix cache is not in the MLX allocator.** When 4 x 32K prompts finished, the sampler shows MLX active going
  from 33.0 to 33.3 GB while hot-cache bytes went 0.07 to 2.09 GB (series, 20:54:13). It is host memory in the server
  process, which is what the roughly 2 GB between process footprint (45.9 GB) and MLX active + pool (43.7 GB) at the mix peak
  is. So in the peak row above the 4.4 GB "partial KV, state and transients for eight sessions" should read about 6.5 GB
  (39.5 active - 33.0 weights), and the hot cache is an additional host-side 2.1-3.9 GB, not part of the 39.5.
- **Retained after completion (Observed).** With nothing running, MLX active returned to 33.28 GB (weights + 0.25 GB) and
  the allocator pool to 0.0 GB: no leak, the pool is released. What stays is the hot cache only: 2.09 GB after four 32K
  prompts (0.52 GB each, against 0.65 GB live KV), 3.86 GB after the mix.
- **Agent hit rate does not depend on the hot cache size here.** R12 (`r12-prefix-reuse.md`): later turns are 89-92% cached
  from a cache that grew to 3.2 GB. `hot-ab-h4/h8-r1` (`agent-shared`, one run each, hot cache 4 GB vs 8 GB): footprint
  41.6 vs 40.7 GB, agent TTFT p50 8.9 vs 8.3 s, SSD cache 2.80 GB in both. n=1, so only "no difference seen"; the working set
  (2.8-3.2 GB) fits in either cap, so this does not test eviction.
- **Candidate for I (not built, not measured as a change): admit to the hot cache on second touch, or lower the cap.**
  Unique one-shot prompts (API calls, first turns) are written through to SSD already; a RAM copy only helps when the same
  prefix is read again soon. Memory freed: at the production 8 GB cap, a long-running server with mostly unique prompts would
  hold up to 8 GB of host memory for nothing (measured growth: 0.5 GB per 32K prompt, 3.9 GB after one mix); a 4 GB cap frees
  up to 4 GB, second-touch admission frees nearly all of it for unique traffic. Cost to measure before adopting: the TTFT of
  a prefix restored from SSD instead of RAM on the agent scenario, with a working set larger than the cap. Small code
  change (an admission flag in the cache manager), so it is a reasonable I candidate once that single A/B is run; the cheap
  first step needs no code: `cache.hot_cache_max_size` 4GB.
- **Sched-d's padding data** (`batch-padding-probe.jsonl`, Qwen4 shape): stock rectangular batch KV for 3 x 4K + 100K is
  7.63 GB against 2.14 GB of own KV; with the production capacity patch the join peaks +8.67 GB for an 8.75 GB result (no 2x
  transient) but padded banks are 1.15-1.28x stock. Not re-measured here; allow 15-25% on padded bytes in any budget.
- **Largest consumers by class:** weights 33 GB (fixed; PLE 11.9 stays resident per the owner), then prefill-time state and
  transients (about 6.5 GB for eight concurrent prefills), then the hot cache (2-8 GB host, reclaimable), then padding. The
  matching fix classes: KV quantization shrinks only the live-KV share of the second; the hot-cache policy is the largest
  reclaimable item and needs no kernel work.

## Hot cache 0 vs 8 GB on `agent-tools` (B-fixed, max_concurrent_requests 4, n=1 per arm)

Build: `exp/base-next` (upstream main `5872dbca` plus #5998) with only the stale-decode-pads fix (`fix/qwen4-stale-decode-pads`,
one 16-line patch to `qwen35_padded_row_attention.py`, applied to a scratch copy of the tree; the copy carries the memory tracer),
same seed and prompts, fresh server per arm, SSD cache cold, queued back to back by the same script (hot8 first, then hot0; the first hot0
attempt died at start because the harness coerced `0` to an integer, rerun with `0B`; the server then ran unchanged).
Raw: `results/raw/bfixed-agent-hot{8,0}.jsonl`. Not an ABBA: one pair, so only differences much larger than the spread inside
a run mean anything (the first-turn TTFT p50 alone moved 23 to 25 s between arms with nothing different about those requests).

| | hot 8 GB | hot 0 |
|---|---|---|
| cached share of prompt, turns 1-4 | 0.888, 0.903, 0.911, 0.919 | 0.889, 0.903, 0.910, 0.918 |
| agent TTFT p50 by turn 0-4 (s) | 25.3, 7.4, 3.9, 3.5, 1.2 | 23.3, 13.3, 5.5, 3.0, 2.1 |
| agentA / agentB / short TTFT p50 (s) | 5.35 / 4.03 / 12.2 | 4.85 / 4.16 / 10.3 |
| SLO attainment | 0.625 | 0.542 |
| peak process footprint | 42.4 GB | 39.8 GB |
| hot cache held (sampler max) | 1.73 GB | 0 |
| after completion: MLX active, pool | 33.0-33.2 GB (weights), 0-0.9 GB | 33.1-33.3 GB, 0-0.6 GB |
| SSD cache at end | 3.22 GB | 3.29 GB |

- **Measured.** Cached-token share is identical: the SSD cache serves every hit the hot cache would. Dropping the hot cache
  lowers peak footprint by 2.6 GB (the hot cache held 1.7 GB; the remainder is run-to-run variation, not explained).
- **Measured, weak.** Turn-1 and turn-2 TTFT p50 were higher without the hot cache (7.4 to 13.3 s, 3.9 to 5.5 s) and lower or
  equal at turns 3 and 4; the class medians point both ways (agentA 5.35 to 4.85 s, short 12.2 to 10.3 s). Taken together this is
  **no difference established** on first-token latency, with attainment 0.625 against 0.542 (15 against 13 of 24 requests) inside
  what a second run would move. The restore from SSD is not expensive enough to show at this size.
- **Retained after completion.** Both arms return MLX active to the weights (33.0-33.3 GB) and the pool to under 1 GB; the hot
  cache is the only retained state (1.73 GB at the end of the run in hot8).
- **Decision for I.** "Admit on second touch" is wrong for this workload: an agent's next turn reads the blocks its own previous
  turn just wrote, which is a first re-read of a block seen once. A lower cap is the safe form: with a 3 GB agent working set,
  4 GB loses nothing (`hot-ab-h4/h8`: same TTFT, same SSD cache), and under unique traffic it caps the host-memory cost at 4 GB
  instead of 8. Dropping the hot cache entirely frees 2-4 GB here and costs nothing measurable at n=1, but is not shown safe
  for larger working sets or a loaded SSD. Recommendation: set `hot_cache_max_size` to 4GB in B (a settings change, no code); do not
  build a second-touch admission policy.

## Hot-cache policy: offline replay (decided without a further GPU run)

**What ships.** Per-model LRU (`OrderedDict`, oldest first) plus a process-wide `SharedHotCacheBudget` that evicts globally by
LRU but takes a block with no resident child first, so chains are cut from the tail. Every store is written through to SSD and
a block loaded from SSD is promoted into RAM. There is no frequency, probation or per-use value in it, and the scheduler can
already `shrink_to` the budget under pressure (`releasable_bytes`).

**Replay** (`scripts/hot_cache_replay.py`, CPU only): rebuilds each request's 256-token block chain from request records
(shared head per class, job-private body, turns extending their own chain), treats SSD as holding every stored block, and
replays admission/eviction of the RAM copy. Inputs: `bfixed-agent-hot8`, `hot-ab-h8-r1`, `r07-res-r1..3` (all
unique-prompt steps plus the r07 agent step), alone and interleaved to imitate a long-lived server: 179 requests over about
18 min of trace time (idle gaps between steps compressed). Block = 5.6 MB (256 tokens x 21.7 KB). Restore cost is bytes over an **assumed** 1-3 GB/s; SSD read speed was not measured here.
The traces hold 4-8 concurrent agent sessions; more sessions mean a larger working set (below).

| result (interleaved trace) | LRU leaf-first (shipped) | 2Q | W-TinyLFU | shared-prefix priority |
|---|---|---|---|---|
| RAM hit rate on re-read blocks, cap 1 GB | 0.957 | 0.335 | 0.727 | 0.939 |
| cap 2 GB / 4 GB | 1.000 / 1.000 | 1.000 / 1.000 | 0.691 / 0.716 | 1.000 / 1.000 |
| SSD GB read at cap 1 GB | 0.8 | 12.7 | 5.2 | 1.2 |

- **Derived.** LRU stack distance of every re-read block (distinct bytes touched since its last use): p50 0.36 GB, p99 1.18 GB,
  max 1.22 GB. A 2 GB cap holds all of it; the agent trace alone gives p99 1.22 GB.
- **Derived.** 88% of blocks ever admitted are never read again (unique prompts); at the 8 GB production cap the cache
  holds 6.8 GB on average (peak 8) for a reuse working set of about 1.2 GB.
- **Derived.** The restore cost avoided by RAM over the trace is at most 0.8 s of SSD reads at a 1 GB cap and zero at
  2 GB, while the unavoidable re-prefill of new blocks is 761 s. Per block, a restore (5.6 MB at 1-3 GB/s, 2-6 ms) is 1-3% of
  re-prefilling it (176 ms at 1.45K tok/s), so the hot cache's value is only that small delta. This matches the A/B (no TTFT difference at
  n=1).
- **Frequency and probation policies lose.** Reuse in this workload is recency-driven (the next turn reads what the previous
  turn wrote, once), so 2Q and TinyLFU, which discount blocks seen once, miss them (RAM hit 0.34 and 0.73 at 1 GB against 0.96
  for LRU). Shared-prefix priority equals LRU here because the shared heads are also the recent ones.
- **Pressure-adaptive cap**: no benefit shows because the trace never makes live KV the constraint (nothing swapped); it stays
  a safety net, not a gain, on this evidence.
- **Not tested:** many concurrent agents (working set scales with sessions x context x 21.7 KB: 16 sessions of 30K tokens
  would need about 10 GB to stay in RAM), real captured agent traces (these are generated prompts), SSD contention while
  restoring and writing, and the restore cost of GDN sidecars.

**Verdict.** No new admission policy: replay finds none better than the shipped LRU at any cap. The change worth making is a
**cap**, sized to the live reuse working set (roughly sessions x context x 21.7 KB, 2-4 GB for the traces here) instead of a
fixed 8 GB. That is a settings change for B (`cache.hot_cache_max_size` 4GB). A pressure-adaptive cap (budget `shrink_to`
when live KV plus weights approach the ceiling) is the form that scales up for many sessions, but nothing here shows it is
needed. No implementation and no further GPU pair: the replay and the 0-vs-8 GB pair agree.

## The 45.9 GB footprint against the decomposed items

Process footprint peaked at 45.9 GB in `mem-decomp-res`; MLX active + pool peaked at 43.7 GB, and the hot cache held up to
3.9 GB of host memory. These do not add up to a clean partition and are not forced to: footprint is read from the OS about
once a second, the MLX counters and the hot-cache size come from a 1 s sampler in the server, the three peaks are not at the
same instant, the hot cache may overlap MLX buffers it still references, and Python and host buffers are in none of the
counters. The roughly 2 GB gap is reported as a gap.

## Kept on record, not pursued

NVFP4/compact-indexer variants of the QSA cache: not ported. Reopen if memory starts to bind after concurrency rises (it did not
at any SLO-feasible level here).
