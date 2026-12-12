# Roadmap (reset 2026-12-12, owner direction)

R01–R12 are candidates, not a checklist. Order follows measured cost. The lead keeps this
file, the GPU queue and the close-out criteria.

## Comparison arms

- **P**: original production (concurrency 1, as deployed).
- **B** (`optimized-baseline`): latest upstream with the best *settings* only, none of our
  fixes. If B crashes at high concurrency that is recorded as a B stability failure.
- **B-fixed**: B plus only the fixes required to run it (now: stale decode pads, #105), labelled
  as such; the common baseline for performance work.
- **I** (`integration/m4-max-64gb`): B plus our code changes, updated as each one is confirmed.

Settings gains (P→B) and code gains (B→I) are reported separately.

## Experiment card (required before any GPU run)

1. Hypothesis.
2. Metric it should move, and by how much to matter.
3. Smallest test that decides it (microbenchmark first; end-to-end only after a gain).
4. Success / close-out condition.
5. Decision it feeds (develop, integrate, drop).

## Owner rules (2026-12-12)

- No hard thresholds: a low-risk, stable 3–5% gain is worth keeping; gains accumulate.
- Value is not only throughput: memory footprint, prefill peak, P95 latency and KV-move cost
  all raise real serving capacity.
- New GPU runs only when the result changes a technical decision; otherwise use existing data.
- A change that shows nothing end-to-end is not dropped until it is confirmed to run on the
  intended code path and not to be masked by another bottleneck.
- No routine reboot; act on memory pressure / swap / background load only if it affects a test.
- Production stays off until the final verified version (P->B->I); 2 h stability run, then
  monitor memory, swap, error rate after go-live; auto-rollback on failed deploy.
- Upstream PRs with real gains are opened without asking: duplicate check, correctness tests,
  reproducible benchmark; handle CI, DCO and review comments.

## Close-out scope (2026-12-12, owner)

- Only #107 (adaptive MTP + standalone MTP-batch fix), #112 (in-flight prefix, drop the #6278
  dependency if cheap), #108 (why serving aggregate falls while pure decode scales 82→304 tok/s
  at B=1→8, 4K, MTP off). No new research items without bottleneck evidence.
- Integration and deploy do not wait for upstream merges. Gains reported in three parts:
  upstream version (P→N), settings (N→B), code (B→I).
- Hot cache: LRU kept, cap 4 GB; reports separate the configured cap from measured usage.
- NVFP4, ragged KV, SSD paging: closed for this round.

## Priority (2026-12-12, owner, superseded by close-out scope)

- P0 memory: measured decomposition of the ~48 GB footprint, per-session and per-phase growth,
  retained-after-completion memory, padding/copies (#109). Fix class chosen from the largest consumer.
- #107 decode batching + #108 scheduler timeline + #109 together name the bottleneck.
- Confirmed bug fixes go upstream immediately as independent PRs.
- PLE stays resident; not closed permanently.

## Priority now (earlier)

1. **Baseline reconciliation (settled, no run)**: 58 tok/s is end-to-end (2.45 s prefill of
   4.1K tokens + 256 output tokens); decode alone is ~131 tok/s (TPOT 7.6 ms) at 4K context.
   The earlier 150–159 tok/s was decode-only on a shorter prompt; no regression indicated.
2. **Optimized baseline B**: concurrency 1/2/4/8 × MTP off/on/depth, hot cache, chunk step,
   PLE resident; base P-src vs N-src.
3. **Bottleneck breakdown** on 4K×8, 32K×4, 128K+3×8K, shared-prefix agents, mixed arrivals:
   queue / prefill / decode / QSA indexer / QSA attention / MoE / HC / GDN / MTP
   draft-verify-rollback / KV alloc-copy / prefix restore-snapshot / sync / PLE / SSD.
   Lead question: per-stream TPOT rises ~8 ms → ~90 ms from c=1 to c=8, so aggregate decode
   does not grow with batch. Why?
4. **Reopened**: QSA KV quantization as *capacity* (sessions per memory budget at equal SLO);
   #6079 parts portable to M4; PLE direct-I/O/row cache (cost model before code);
   active KV SSD paging (whole-session memory accounting, not one 128K KV).

## Closed with evidence (kept)

- mmap PLE (`qwen4_ple_ssd_offload`) on realistic text: −12 GB but prefill 2–3× slower
  (r07-*). Resident stays the default. Direct I/O/row-cache variants reopened above.
- Wider prefill chunk (8192): slower on M4 (r12-prefill-throughput).

## Deferred, with record (2026-12-12)

- KV quantization, ragged KV, SSD paging: not the bottleneck on clean runs (#109: latency
  unchanged at 0.2–0.9 GB vs 12–16 GB swap-in); not closed. NVFP4 + compact indexer would save
  ~8.6 GiB at 8×64K (r05-6079-review.md); no 8.8K-line port now; reopen if memory binds once
  effective concurrency rises.
- Hot prefix cache: policy chosen by offline trace replay (LRU vs frequency-aware admission,
  recent/frequent split, shared-prefix priority, restore-vs-reprefill value), one GPU check.
- scheduler.py changes: one worktree per agent with declared function scope; the lead
  integrates and runs regression.
