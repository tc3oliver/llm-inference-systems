# R12: where Qwen4 prefill time goes on an M4 Max

Written 2026-12-12. Question: aggregate output is flat near 60 tok/s from 1 to 32 concurrent requests, because
prefill (about 1.2K tok/s at ~3K-token prompts) gates everything. Where does prefill time go, and is there headroom
outside the scheduler?

## Setup

Backbone-only prefill, in process, on the base-next build (`experiments/base-next.md`), Qwen4-35B-A3B oQ4e (PLE
resident), MTP off, random token ids (seeded), cold cache, chunked exactly as the scheduler does (one eval per
chunk). Each cell is preceded by warm-up runs at 2K and 8K so per-shape compilation is excluded. This leaves out the
LM head, MTP priming, SSD-cache writes and all scheduler overhead. One machine, other jobs queued around it through
the GPU lock; repeats are listed so the spread is visible.

## What was read, not measured

- `prefill_batch_size=1` in the scheduler's batch generator: prefill runs one request at a time. External prefill
  proceeds chunk by chunk and is interleaved with decode of running requests by the decode-fairness logic. So
  concurrency cannot raise prefill throughput, and total tok/s at c=1..32 is bounded by one stream of prefill.
  **Observed** in source (upstream main at the base-next commit); not exercised here.

## Measured

Prefill rate, backbone only (**Measured**, 3 repeats at 8K, 2 at 32K):

| prompt | step 2048 | step 4096 | step 8192 |
|---|---|---|---|
| 8K | 5.63 to 5.66 s (about 1,455 tok/s) | 5.34 to 5.38 s (about 1,535 tok/s) | 7.9 s (1,031 tok/s, one run) |
| 32K | 24.6 to 25.2 s (about 1,330 to 1,350 tok/s) | 30.2 to 31.9 s (about 1,050 tok/s) | 30.1 s (1,090 tok/s, one run, before warm-up was added) |

- The server-measured rate for the same model in earlier research POC records was 1,640 tok/s at 8.4K tokens, so
  this standalone loop is not hiding a large scheduler cost; it is not faster than the server either.
- A chunk of 8192 (the "wide" step, 8192 only when expert offload or NAX hardware selects it) is slower on this
  machine: 1,031 against 1,455 tok/s at 8K. A 4096 step is 5% faster at 8K and 25% slower at 32K, so only a
  context-dependent step could use it, for about 5% on short prompts.
- Rate falls from about 1,455 tok/s at 8K to 1,350 at 32K: the QSA/indexer share grows with context.

Share of prefill time by module. Two methods, because each is biased:

| module | sync-per-module (32K, step 2048) | ablation, module stubbed to zeros (32K) |
|---|---|---|
| MoE block | 10.2 s, 35% | **-10.6 s, 44%** (8K: 43%) |
| GDN (linear attention) | 6.9 s, 24% | -9.4 s, 39% (biased) |
| QSA attention | 5.2 s, 18% | -8.2 s, 34% (biased) |
| hyper-connection (both) | 3.4 s, 12% | not ablated |
| PLE | 2.8 s, 10% | -3.2 s, 13% (biased) |

Plain total: 24.2 s. The sync method inserts a device sync around every module, so its total is larger than the plain
run (28.8 s against 25.5 s at 32K, and far larger at 8K where the PLE number is inflated by waiting). The ablation
method is only clean for the MoE block: zeroing the attention or PLE output makes every token route to the same
experts and makes the MoE cheap, so the other three ablation numbers overstate their module. Best reading: MoE
about 40 to 44%, GDN about a quarter, QSA about a fifth, hyper-connection about a tenth, PLE about a tenth. Treat
the split as an estimate with that uncertainty, not as exact shares.

MoE matmuls (one layer, random 4-bit weights, uniform routing, 2048 rows, **Measured** microbenchmark):

| path | time | rate |
|---|---|---|
| stock `gather_qmm` (sorted) | 12.7 ms | 8.1 TFLOPS |
| weights pre-dequantized to bf16, `gather_mm` | 9.8 ms | 10.6 TFLOPS |
| dequantize each chunk, then `gather_mm` | 30.4 ms | n/a |

At 4096 and 8192 rows the stock path reaches 8.6 and 8.9 TFLOPS; the pre-dequantized path 11.1 and 12.2. Group size
32 and 64 gave the same times. In the real model one MoE call costs about 16.6 ms at 2048 tokens (10.6 s over 640
calls), so about 4 ms per call, a quarter, is outside the expert matmuls: router, shared expert, combine.
Routing in the real model is not uniform, so the real matmul efficiency may differ from this.

## Reading

Prefill is close to compute-bound. The stock MoE matmul already runs at 8 to 9 TFLOPS against about 11 to 12 for a
bf16 dense gather on the same GPU, so a better matmul kernel is worth at most 20 to 30% of the MoE share, and the
only route to it found here (pre-dequantizing) costs about four times the weight memory, which does not fit. The
dequantize-per-chunk route is slower than stock.

## Ranked opportunities

1. **Do less prefill (largest, outside kernels).** Everything above says one prefill stream is near its ceiling, so
   goodput under concurrency comes from fewer recomputed tokens: prefix-cache reuse across tenants and turns
   (upstream #5944 snapshots the decode-end state so a follow-up resumes at the reply end; #6278 stops one deferred
   request stalling admission), and ordering requests so shared prefixes hit the cache. Not measured here.
2. **MoE router, shared expert and combine (about a quarter of the MoE share, so about 10% of prefill).** Fusing
   them is a kernel POC in the fork, outside the scheduler. Not attempted: it needs real routing statistics first.
3. **Context-dependent chunk step**: 4096 while the cache is short, 2048 beyond. About 5% on short prompts, nothing
   at 32K. Scheduler territory; reported to its owner.
4. **Do not widen the step on this hardware**: 8192 is 29% slower at 8K.
5. **GDN (about a quarter)**: a chunked kernel exists upstream; whether the M4 path is sub-optimal is not measured.
   A per-kernel Metal capture would be the next step.
6. Lossy options (SpecPrefill, skipping prompt tokens) cut prefill but need a quality gate; excluded here.

## Not established

Split inside GDN, QSA and hyper-connection; the cost of MTP priming and SSD cache writes during prefill; any
gain from the opportunities above. No POC was built: the top item is not kernel work and the second needs routing
statistics first.

## Raw outputs

Scratch directory outside this repository; the harness scripts are `prefill_prof.py` (plain, per-module sync and
ablation modes) and `moe_micro.py`.
