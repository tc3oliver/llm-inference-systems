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

## Result (2026-12-05)

Data: `data/raw/concurrency-oq4h-hc8.jsonl`, 42 rows (one per request), oMLX 46a31ded, oQ4h-hc8, three rounds with the
arm order reversed in round 1. Every row has 256 output tokens and `reasoning_tokens` 0, every group has all its slots,
and the prompt was fully cached on every request (`cached_tokens` 1124). Graded by `scripts/grade/concurrency.py`
(Measured; the arms alternate within every round).

| c | off, aggregate tok/s | mtp1, aggregate tok/s | Benefit | Reading | off, per request | mtp1, per request |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 98.7 | 128.2 | 1.299 | not graded | 101.2 | 132.6 |
| 2 | 159.1 | 183.4 | 1.153 | not graded | 83.1 | 96.3 |
| 4 | 221.1 | 242.4 | 1.096 | graded: useful | 58.5 | 64.3 |

Medians over three rounds. The graded level is c4, where the benefit is 1.096, above 1.05: by the rule MTP stays
useful under concurrency. Without round 0 the c4 benefit is 1.103, the same reading.

Scaling, aggregate tok/s at c over the same arm at c1 (not graded): MTP off 1.61 at c2 and 2.24 at c4; MTP depth 1
1.43 and 1.89. MTP keeps a lead at every level, but its lead narrows as requests are added (1.30, 1.15, 1.10), so
the aggregate gain at c4 is about a third of the single-request gain (Derived). The run does not say why
(Not established); batching rows may leave fewer idle cycles for drafts to fill, but nothing here isolates that.

Round 0: the `mtp1` c2 group ran at 153.9 tok/s against 184.3 and 183.4 in the other two rounds, so its median is
unaffected but its first round is not typical, and the cause is not identified. Excluding round 0 moves the c2
benefit from 1.153 to 1.154 and the c4 benefit as above. The round-0 `mtp-off` rows also sampled about 1.8 GB of
RSS against about 32 GB elsewhere; that is not quoted.

The acceptance of the depth-1 draft at c1 is 0.798 (pooled over rounds); above c1 it is null, as predeclared.

Not established: how this behaves with distinct prompts per request (all slots here shared one cached prefix, so
this measures decode batching, not prefill contention), at other prompt lengths or depths, on other checkpoints,
or at concurrency above 4. The aggregate figure includes the group's prefill and first-token time and is
end-to-end throughput, not decode throughput.
