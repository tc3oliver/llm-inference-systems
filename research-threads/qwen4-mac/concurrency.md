# Does MTP depth 1 help or hurt when several requests run at once?

Written 2026-12-05, before any run of this experiment.

## Question

Every MTP number so far is single-request (`data/raw/mtp-oq4h-hc8.jsonl`). oMLX batches concurrent requests,
and its MTP verification is shared between rows only when they are at equal depth and aligned; otherwise rows
decode normally. If concurrency breaks that alignment, MTP's single-request gain may shrink or reverse, and
the cards' "recommended" wording would be wrong for a multi-user server.

## Arms

oQ4h-hc8, one server build, PLE table resident, thinking off, 1K code prompt, 256 output tokens, warm prefix
cache, thinking off (`config/10-concurrency.yaml`). MTP off vs `mtp_fixed_depth: 1`, at 1, 2 and 4 identical
requests issued together, three rounds. The arm order reverses on the second round.

Identical prompts mean the slots share one cached prefix. That is a simplification: a real multi-user load
has distinct prompts, so this measures decode batching, not prefill contention.

## Primary metric

`group_output_tps`: the sum of the slots' output tokens over the wall time of the whole group, median over the
three rounds. Secondary: median per-request `decode_tps`, which shows what one user sees. The aggregate
includes the group's prefill and first-token time, so it is end-to-end throughput, not decode throughput.

## Reading the result

Per concurrency level, the MTP benefit is `group_output_tps(mtp1) / group_output_tps(off)`.

- **Validity first.** Rows count only with `reasoning_tokens` 0 and 256 output tokens per slot. Acceptance is
  null above c1 because log lines cannot be attributed to a request; it is not read.
- Benefit of 1.05 or more at c4: MTP stays useful under concurrency.
- Benefit of 0.95 or less at c4: MTP hurts at that concurrency, and the cards say it is for single-user use.
- Between: no difference is claimed at that level.

Scaling (`group_output_tps` at c over c1, for the same arm) is reported beside it and is not graded.
