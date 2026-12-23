# MLX.fast Qwen4-35B-A3B engine: what to take

Read 2026-12-23: [engine repository](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine) at `0e4fb1be`
(MIT, some Apache-2.0 files) and the [leaderboard](https://www.yukon.org/mlxfast?benchmark=qwen4-35b-a3b&platform=mlx).
Source and contract reading only. Nothing of the engine was built or run, and its per-commit gains are the
solvers' own claims.

## What the score measures

- Per prompt `prefill_gain^0.25 × decode_gain^0.75` against a serial control with no MTP, averaged over 3 prompts.
- M5 Max 128 GB, batch 1, greedy, 512 prompt tokens, 128 decode tokens.
- Top run (reported by the public leaderboard API, not verified here): decode 132 → 621 tok/s by mean seconds per token. Per prompt it is
  1.9×, 16× and 24×; the two large ones are prompts whose output repeats the prompt. The headline does not
  transfer to general serving (**Inferred**).
- Gate: exact tokens on the timed window, plus 64 teacher-forced steps that allow 10% mismatch.

## Decisions

| technique | class | reason |
|---|---|---|
| Native MTP | Existing | fixed depth 2 in production |
| Context-copy, base rule | Existing | oMLX `context_copy.py`, which the engine credits as its base |
| Context-copy: head-gated short match | Rejected | replay passed its screen; on the model 1.5% fewer cycles and no time gain, see [README.md](README.md) |
| Context-copy: resume after edit | Deferred, not measured on a model | replay upper bound 3.8%, itself under the 5% line |
| Context-copy: repeated omission | Rejected | replay upper bound 0.0% |
| Adaptive draft depth | Existing | oMLX has a depth sizer and batch policy; fixed depth 3 was slower here |
| Wide verification (24–128 rows), prefix pairs | Rejected | single row only, high correctness surface, payoff tied to copy-heavy prompts |
| Fused routed decode, row-exact verify windows | Existing | jundot/omlx#5998 and upstream kernels |
| Deferred GDN state | Rejected | cache operations are 2.2% of logged MTP decode time in production, which bounds the gain if they are the only cost it removes |
| Draft-head shortlist, drafter requantization | Rejected for now | the whole MTP head is 10.3% of that time |
| Error-bounded matmul, matrix-unit kernels | Rejected | needs M5 matrix units; the production machine is an M4 Max |
| Output-head screen, 20-bit scale packing | Rejected | `lm_head` compression already failed here; no evidence of a gain on M4 |
| Prefill MoE grouping, GDN and hyper-connection fusion | Deferred, not measured | large Swift-to-oMLX port; on requests over 8K tokens the prefix cache already serves 97% of prompt tokens |
| Readback spin, engine QoS, early submission | Deferred, not measured | spinning costs a core |
| Kernel auto-race at load | Rejected | non-reproducible kernel choice |

Nothing is classed Confirmed: no technique has evidence on this hardware and runtime that was not already in the stack.

## Production traffic behind those reasons

**Observed**, production server logs from 2026-12-16 23:09 to 2026-12-23 22:00, aggregates only
([data/production-traffic.csv](data/production-traffic.csv); ratios below are **Derived** from it):

- 13,286 chat completions; median prompt 1,008 tokens, median output 65.
- Requests over 8K prompt tokens: 4.4% of requests, 26.5% of request wall time.
- MTP: 63% acceptance, 2.25 tokens per cycle. All 12,796 logged MTP activations were at batch size 1.
- Copy drafts: 99,529 of 143,888 accepted, in 2.9% of cycles.
- Prefix restores over 8K tokens: 96.9% of prompt tokens came from the cache.
- Time split over logged MTP stages: backbone 87.0%, MTP head 10.3%, cache operations 2.2%, sampling 0.5%.

**Not established:** that this week of traffic represents agentic coding in general.

## Current bottlenecks and next candidates

- Decode is backbone launches: 87% of logged MTP stage time. Fewer drafter refinements cannot remove that.
- Uncached prefill: the first turn of a long session (p99 prompt 79K tokens). Serial and compute-bound
  (qwen4-serving). Worth a study only with a profile showing which prefill stage dominates on M4 Max.
- Long-request share of the traffic: 4.4% of requests, 26.5% of wall time. Any next study should report it separately.
