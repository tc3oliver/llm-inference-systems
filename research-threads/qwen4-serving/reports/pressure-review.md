# Memory-pressure review of completed experiments (data only)

Written 2026-12-12; no new runs. Question: which conclusions could have been moved by memory pressure that is not the
runtime's own? Sources: every `results/raw/*.jsonl` (per-step `sample` and `summary` rows), job windows from the GPU
queue log, and the owner's timeline (fseventsd held about 10-14 GB until it was restarted at about 20:18, the dev
stack was stopped at about 20:30; all times local, same clock as the queue log).

## What the data shows

- Before about 20:18 the machine ran with far less free memory and far more swap traffic than after 20:30, at the same
  oMLX footprint. Same step, pre vs post: `short-4k:8` min free 10-16 % vs 21-26 %; `mix-128k+3x8k` min free 9-10 % vs
  18 %, swap-in 6-16 GB per run (58-150 MB/s) vs 0.0 GB; `agent-shared` swap-in 2-10 GB vs 0.0-0.3 GB.
- Swap-in volume per step comes from the cumulative `vm_stat` counters in `sample` rows (present in `ab-mc8-*` and
  later runs; `baseline-*` and `qsa-c-*-r1` predate them, and `swapouts` exists only from `mcsweepN-*` on). Idle-before
  swap rates exist only for jobs after about 21:12 (all 0-5 MB/s).
- Clean steps exist on both sides of the restart (swap-in under 1 GB, min free above 20 %): `short-4k:1`, `short-4k:4`,
  `ctx-32k:1`. Their numbers agree pre and post (short-4k:1 aggregate 54-61 tok/s, TPOT 0.0070-0.0078 s both sides).
- Even where swap-in was large, the headline throughput barely moved: `mix-128k+3x8k` aggregate 6.7-7.9 tok/s pre vs 6.4 post;
  `agent-shared` mc=8 23.4-27.4 pre vs 24.6-29.9 post; `ctx-32k:4` 4.1-4.9 vs 4.6. The one visible shift is
  `sustained-mixed` (33.2-34.8 pre vs 36-41 post, about 10 percent) and the resident-PLE `mix` (below).

## Classification and what could flip

| conclusion | window | class | decision could flip? | smallest re-run |
|---|---|---|---|---|
| #100 production base = base-next (P/N), R crashes (`ab-mc8-*`) | 16:55-20:17 | short-4k, ctx-32k:1: (c). agent-shared, mix128, ctx-32k:4: (a), heavy swap-in, but equal across arms and rounds (matched in time) | no: P=N holds on the clean steps, and agent-shared N 24.3-27.4 matches the clean post-restart N run (24.6, `mcsweepN-mc8-o4`). The R crash is a `KeyError` in code at `api-1k:4`, swap-independent: (c) | none |
| #93 baseline numbers (`baseline-*`) | 15:26-16:37 | 4K steps (c); mix, sustained: (a), min free 6-12 % | absolute P numbers for mix/sustained only (about 10 % low); not the shape of the result | one P (production) run of `sustained-mixed` mc=8 and `mix-128k+3x8k` if the final B/I comparison needs P's absolute numbers |
| mc sweep, MTP on/off (`mcsweepN-*`, `mtpab-*`) | 20:47-22:30 | (c): swap-in at most 0.8 GB, idle 0-5 MB/s. One step flagged: `mcsweepN-mc1-o5` sustained swap-out 5.2 GB, its numbers equal the first mc=1 pass | no | none |
| hot cache 4 vs 8 GB (`hot-ab-*`, 18:57-19:24) | pre | (a) both arms, swap-in 1.2 vs 3.2 GB | no: the clean post-restart pair `bfixed-agent-hot0` vs `hot8` (swap-in 0.0 / 0.5 GB) agrees (agg 30.5 vs 29.5, both within noise) | none |
| PLE resident vs mmap (`r07-*`) | res 17:03-19:06, mmap 17:30-20:09 | resident: (b), its own 48 GB footprint, swap-in 12-16 GB on `mix`, min free 5-8 % (a valid result: the cost of resident); mmap: 29-37 GB footprint, little swap | no: resident is ahead in aggregate (mix 12.7-13.6 vs 7.7-8.0 tok/s, zh-4k:1 48-65 vs 22-34), and the one post-restart resident run (`mem-decomp-res`, mix 14.4 tok/s, swap-in 0.9 GB) is 6-13 % better than the pressured ones, not worse. Pressure cost resident about 10 %, the gap is 40-70 % | none for the direction; a post-restart mmap `r07-mix` if the size of the gap is quoted |
| QSA KV quant (`qsa-c-*`) | 15:47-18:28 | (b)+(a): footprint 43-48 GB, min free 5-8 %, swap-in 29-31 GB per `qsa-32k:4` run (r2); r1 lacks counters | possibly: a8unf TPOT p50 at c=4 is 0.057-0.063 vs bf16 0.024-0.045 and TTFT p95 165 vs 149 s, and both arms ran under swap that is the same order as the effect; peak footprint is 47.7 vs 47.2 GB (no saving visible) | `qsa-32k:4` bf16 vs a8unf once each, post-restart, order a8unf, bf16 (2 jobs) |
| scheduler S vs N at mc=4 (`sched-ab-mc4-*`) | 18:51-19:49 | (a) both arms, similar swap (17-24 GB in), matched in time | no (7.1 vs 7.0 tok/s, equal) | none |
| scheduler S vs N tight (`sched-tight-*`) | N 20:01, S 20:41 | N under pressure (min free 10 %, swap-in 3.5 GB), S after restart (22 %, 0.3 GB): not a matched pair | yes: S shows 7.0 vs 6.0 tok/s (+17 %) and equal TTFT/TPOT, while the pressure-matched mc=4 pair shows 0 | `sched-tight-N` once post-restart (1 job, about 4 min) |
| prefix reuse hit rates (`pfx-*`, `ifp-*`) | 19:40-22:32 | hit rate (cached/prompt tokens): (c), a cache-key property; latency fields in the pre-20:18 files: (a) | no for hit rates | none |
| admission (#95/#104) | uses `sched-*` | see the two scheduler rows | see above | see above |
| long-context prefill profile (#102) | not in `results/raw/` | not reviewed here (no rows) | n/a | n/a |

## Limits

- Pre/post comparisons across different builds or settings (the `tr-*` and `sched-*` arms differ in build) are not
  matched pairs; where used above they only show that a headline number did not shift by more than the round spread.
- "External" versus "oMLX's own" pressure is inferred from the owner's timeline and the free-memory shift at constant
  footprint; per-process memory of fseventsd or the dev stack was not sampled in these rows.
- A step with large swap-in and an unchanged result (mix128, agent-shared) shows the result survives that pressure
  at those scenario shapes, not that pressure is harmless in general.
