# R02-R04: MTP rollback, padding-aware admission, batch KV layout

Written 2026-12-12. Runtime: upstream `main` at `5872dbca`; change on branch `exp/admission-control` of the oMLX fork.

## R02: deferred MTP rollback, nothing to build here

Ragged-rollback deferral for `qwen3_5` is merged upstream (#5167). The `qwen4_exp` vendored cache is not covered
(issue #5952, open), and PR #6364 (open) defers its K/V realignment; #6341 (open) stops a plain layer from forcing
a whole-batch realign past the tail limit. #6199 (fused batched GDN verify, per-row deferred rollback) is merged
but absent from the deployed base. R02 is therefore an adoption question, measured by the `base-next-rollback`
arm in `base-next.md`, and no scheduler change was written (it would duplicate #6364).

## R04: the active batch KV is rectangular (Observed, read from mlx-lm `BatchKVCache`)

`merge` and `extend` left-pad every row to the widest row. `filter` only trims padding common to all rows. Ragged or
paged active KV would remove the waste but touches every attention kernel; not attempted.

Probe (`scripts/batch_padding_probe.py`, data `results/raw/batch-padding-probe.jsonl`; real `BatchKVCache` tensors,
Qwen4 shape: 10 full-attention layers, 2 KV heads, head_dim 256, bf16, no model loaded). Measured:

| Rows (tokens) | Padded batch KV | Sum of own KV | Waste |
|---|---|---|---|
| 4 x 4K | 0.31 GB | 0.31 GB | 1.0x |
| 3 x 4K + 100K | 7.63 GB | 2.14 GB | 3.6x |
| 2K, 4K, 8K, 100K | 7.63 GB | 2.17 GB | 3.5x |
| 2 x 131K + 2 x 4K | 10.0 GB | 5.16 GB | 1.9x |

`extend` copies: joining a 100K row to three 4K rows peaked 13.2 GB above the starting point for a 7.6 GB result;
a 4K row joining a 100K row peaked 5.7 GB for 3.8 GB. The peak, not the result, is what the guard must clear.

## R03: padding-aware admission

Before: the guard priced a newcomer at its own tokens, so the padding it forces on the running rows (or that it
receives) was found after the merge, as a rejection or a watermark kill.
Change (`5e660b3b`): `Scheduler._batch_padding_bytes` charges `(newcomer - width) x running_rows` or
`(width - newcomer)` tokens at the model's KV bytes per token. A request that fits alone but not with that charge
is deferred (`_PreflightRejection.defer`), not rejected with a 400; it runs when rows finish. Tests:
`TestBatchPaddingBytes` in `tests/test_scheduler_admission.py`; the guard, preflight, scheduler and QSA memory
test files pass (108 and 458 tests).

Not established: that deferral raises throughput or avoids a kill in a live server (no end-to-end run yet; the
unit tests check the arithmetic and the deferral branch is not exercised against a real batch). Not covered: the
`extend` copy peak above, sliding-window layers (Qwen4 has none), the head-of-line effect (a deferred long request
blocks shorter ones behind it, the existing FIFO `break`), and rows running outside the batch (VLM MTP).

## Memory settings (Derived; one rejection message is the only live input)

The rejection quoted `current 36.69 + KV+SDPA 3.77` against a limit of 40.35 = ceiling 50 - hot cache 7.52 - margin
2.12 (margin about 4.2% of ceiling, Inferred from that one message). The profile prices 23.3 KB per token, so a
131072-token row is 3.05 GB of KV; the 3.77 includes the prefill transient.

| ceiling / hot cache | limit | extra room over 36.69 + 3.77 |
|---|---|---|
| 50 / 8 (rejected) | 40.35 | -0.1 |
| 53 / 8 (now) | 43.2 | 2.7 GB: about one more long row |
| 53 / 4 | 47.2 | 6.7 GB: two more 131K rows (6.1 GB padded) |

Recommendation: keep ceiling 53 (about 83% of 64 GB, leaving the OS and containers their room), lower
`hot_cache_max_size` from 8 GB to 4 GB, keep `max_context_window` 131072. Each GB of hot cache costs a GB of
admission limit one-for-one. Not measured: the prefix-cache hit-rate cost of a smaller hot cache (the SSD tier,
100 GB, backs it), and whether 36.69 GB is the idle baseline or included running rows.

## Update after the end-to-end runs (2026-12-12)

- **Extend copy peak: nothing to fix.** The probe was rerun with omlx's capacity patch installed (rows with
  `"patched": true` in `results/raw/batch-padding-probe.jsonl`; rows without the key are the stock mlx-lm class).
  Joining a 100K row to three 4K rows peaks +8.67 GB for an 8.75 GB result, against +13.2 GB for 7.63 GB with the
  stock class. The patched bank is 1.15-1.28x larger than stock because of its spare capacity, which the admission
  charge does not include.
- **Bypass.** A padding-deferred request no longer blocks later ones: they may pass it for 10 s (untuned), then
  admission stops behind it. Unit-tested (`TestPaddingDeferralBypass`); not exercised end to end.
- **End to end.** Ceiling 48 GB / hot cache 4 GB, mc 4 and mc 8, round 1: no request failed in either arm, so the
  guard did not bind. A tighter pair (ceiling 46 GB) with a rerun of the control in the same pressure window
  showed no difference (see `scheduler-timeline.md`). The change is not shown to help and is not recommended for
  integration on this evidence.
- **Hot cache 8 vs 4 GB**, `agent-shared`, mc 4, one round each: goodput 8.1 vs 8.8 tok/s, TTFT p50 39.16 vs 39.11 s.
  The workload's shared 16K head is about 0.4 GB of KV, so it fits either size; this does not test the cost.
  The second scenario of those jobs (`r07-agent`) crashed with `KeyError: 'BENCH_CORPUS_DIR'` because my script did
  not set the corpus directory (the cause of the rc=1 on both hot-ab jobs).
