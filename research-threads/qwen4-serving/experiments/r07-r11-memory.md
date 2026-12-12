# R07 / R08 / R10 / R11: PLE residency, prefill peak, memory budget, SSD KV

Written 2026-12-12. Machine: 64 GB M4 Max, oQ4e-mtp checkpoint, oMLX build equal to the production
release plus an env-gated per-chunk memory trace (the only code change; branch `exp/prefill-memory`).
Memory numbers are GiB read from the MLX allocator (`get_active_memory`, `get_peak_memory`, pool =
`get_cache_memory`), per prefill chunk. Single runs unless stated; memory is deterministic enough
that repeats agreed to 0.01 GiB (resident arms A/B below).

## What the model holds

- **Observed (safetensors headers).** The checkpoint is about 33 GiB. The N-gram PLE table (128 shards of one
  layer) is 11.9 GiB of it (36%); the rest of the language model is 19.1 GiB, embeddings and head 0.8 GiB.
- A resident load puts all of it in the MLX allocator; `qwen4_ple_ssd_offload` (mmap) reads only the gathered
  rows through the page cache. Idle active memory: **33.1 GiB resident, 21.2 GiB mmap** (difference 11.9 GiB).

## R08: prefill peak breakdown (resident PLE, MTP depth 2, one 109K-token prompt)

| component | size | evidence |
|---|---|---|
| weights incl. PLE table | 32.3-33.1 GiB | Observed: active at first chunk |
| KV + QSA indexer + GDN state | about 20 KB per token: 0.3 GiB at 13K, 1.1 GiB at 54K, 2.2 GiB at 109K | Observed (active growth per request, MTP off) |
| per-chunk transient (4096-token chunk) | 1.1-1.4 GiB peak over active, flat from 4K to 109K context; pool 1.3 to 2.0 GiB | Observed |
| MTP prompt priming | +0.54 GiB peak, +0.77 GiB retained at 109K | Measured: peak 37.53 vs 36.99 (MTP off), same prompt shape |
| request peak | **37.5 GiB** (MTP on), 37.0 GiB (off) | Observed |

- The per-chunk transient does not grow with context in this range, so there is no long-context workspace
  term to trim. Adaptive chunk sizing can recover at most the 1.1-1.4 GiB transient (3%). **Verdict: kill R08
  chunk/workspace work**; not run, because the ceiling is under the 3% bar. Chunk-size effect on speed was
  not measured.
- PR #6169 (bounded QSA prompt-priming growth) applied on the same build: peak 37.18 vs 37.53 GiB at
  109K (-0.35 GiB, one run each). Its reported 18 GB leak is for a 32 GB machine at 200K; at 109K here it is
  small. **Not established** at 200K or on this machine beyond 109K.

## R07: PLE resident vs mmap

### First POC (random-word prompts): misleading, superseded

Random-word prompts drew from a 5,000-word vocabulary, so the same few n-grams recurred and the page cache absorbed
nearly every PLE read: prefill 109K tok/s was 1545 vs 1544 (resident vs mmap) and decode looked equal. That is a
property of the prompt, not of mmap. **Not established** for real text; the matched run below replaces it.

### Matched run on real text (n=3 per arm, rounds ordered res/mmap, mmap/res, res/mmap, same seed per round)

Prompts are windows of real text (Traditional Chinese articles, Python source, an English novel; kinds
`corpus-zh|code|en` in `benchmarks/loadgen.py`), server build as production, MTP depth 2,
`scheduler.max_concurrent_requests=8`, only `qwen4_ple_ssd_offload` differs. Raw: `results/raw/r07-{res,mmap}-r{1,2,3}.jsonl`.
Validity (the gate the earlier pressure experiment failed): vm_stat page-ins are recorded per run; mmap arms read
0.2-0.5 GB per 4K-prompt step against 0.01-0.05 GB resident, and 7.7-9.1 GB in the mixed step against 1.5-1.8 GB.
Cells are r1/r2/r3 medians; `res | mmap`.

| step | TTFT p50 s | TPOT p50 ms | peak footprint GB | SLO attainment |
|---|---|---|---|---|
| 4K zh c1, first request after load | 1.98/2.05/2.06 \| 5.03/4.61/5.43 | 6.7-7.5 \| 8.0-9.6 | 34.7 \| 22.8-23.7 | 1.0 both |
| 4K zh c1, second request | 1.93/2.03/1.87 \| 3.80/3.80/3.56 | 6.7-7.0 \| 7.5-8.1 | 34.8-35.0 \| 23.9-24.1 | 1.0 both |
| 4K zh c4 | 6.2/6.4/5.3 \| 9.5/11.1/7.6 | 29.5-33.1 \| 36.5-41.8 | 36.7-37.4 \| 24.7-26.4 | 0.50 \| 0.25 (all 3 rounds) |
| 4K zh c8 | 9.4/9.7/11.2 \| 14.3/13.7/15.9 | 71-75 \| 68-75 | 39.0-39.9 \| 26.9-27.9 | 0.25 \| 0.12/0.12/0.00 |
| 4K code c4 | 5.3/5.5/5.2 \| 7.2/6.2/6.7 | 28-30 \| 31-37 | 37.6 \| 25.5-26.1 | 0.50 \| 0.25-0.50 |
| 4 agents + 4 short (shared 16K head) | agent 2.9/2.5/2.1 \| 2.8/2.2/1.6 | agent 29-44 \| 32-54 | 41.0-43.0 \| 29.6-31.5 | 0.44-0.56 \| 0.44-0.69 (no difference) |
| 4 x 32K (code, zh) | code 48/55/49 \| 69/77/74 | 74-101 \| 70-78 | 43.9-45.4 \| 31.4-34.1 | 0 both |
| 64K + 4 x 16K zh + 3 x 16K en | long 107/112/110 \| 177/193/174 | n/a | 47.7-49.0 \| 35.8-37.2 | 0 both |
| 126K + 3 x 8K (n=1 per arm) | long 72 \| 81; short 19 \| 27 | long 18.6 \| 14.3 | 41.3 \| 29.5 | 0.25 both |

- **Measured.** mmap loses on real text in every round of every step except the agent scenario: first-token latency
  +40% to +100% (about +1.9 s on a 4K prompt, +20 s on 32K prompts, +70 s on the mixed step), decode (TPOT)
  +10% to +20% at c1 to c4, equal at c8. Footprint is 11-12 GiB lower, stable across rounds.
- **Measured.** The agent step, where shared-prefix requests hit the prefix cache and run few new tokens, shows no
  difference. The penalty is the prefill gather of new text.
- **Derived.** A 4K prompt read 0.34-0.46 GB of page-ins, about 90 KB per token, against about 1.3 KB of actual row
  data per token (16 rows of 80 B): roughly 70x read amplification from 16 KiB page granularity.
- **Measured, memory pressure.** Resident swap-ins during the mixed step were 12-17 GB against 0.3-1.2 GB mmap, yet
  resident was still faster end to end. The machine had 15-20 GB swap in use before any run, from other processes.
- **Verdict R07: resident stays the default.** mmap buys 11.9 GiB nobody needed: no tested scenario came near the
  53 GB ceiling (largest resident peak 49 GB; see capacity-accounting.md).
- **Cost model for an adaptive row cache** (offline trace, CPU only; `ple_trace` over 210K zh, 140K code and 154K en
  tokens, hash replicated from the runtime, first half builds the cache and second half is measured): a frozen cache
  of the 10^5 most frequent rows (8 MB) hits 25% zh, 40% code, 22% en of row lookups; 10^6 rows (80 MB) hits 34%,
  52%, 31%, which equals the "any row seen in the first half" ceiling, so more capacity does not help. Bigram heads
  hit 46-62% and trigram heads 14-42%. **Verdict: a row cache removes at most about a third to a half of reads at
  best on this evidence; it cannot close a +40% to +100% latency gap. Not built.** Limit: the trace is a 200K-token
  sample; a long-lived cache over production traffic would see more repeats (not measured).
- Not established: page-cache behaviour under external pressure (no purge was available, so cold-cache cost is
  the first-request row only, which still had the file recently read).

## R11: SSD KV paging (#6240, #6241) and R10: unified budget

- #6241 (decode-time sparse KV paging) targets KV RAM: at 20 KB per token the whole KV of a 128K sequence is
  about 2.6 GiB, so the best case saves 2.6 GiB per long sequence, and it changes the decode kernel path.
  Not tested; **verdict: low value for this model** until concurrency of long sequences is the binding limit
  (4 x 128K = 10 GiB would then matter).
- #6240 (slab store for the SSD prefix cache) changes the SSD cache backend, not RAM; it was not run (no
  prefix-reuse workload yet). #6098 (cross-layer dedup) and #5666 (GDN codec) are SSD-size/precision items,
  not run.
- R10: measurements show no over-allocation beyond the transient pool; the budget decision is a single choice
  (PLE resident vs mmap, 11.9 GiB). No unified-budget code was written.

## Limits

One machine, one checkpoint, single repeats for memory, two for speed. MTP-off peaks are from a separate arm
run in the same session, not interleaved. Prompts are random words, not natural text, so MoE routing and PLE
row locality are unrepresentative: the mmap decode cost on natural agent traffic is not established here.
