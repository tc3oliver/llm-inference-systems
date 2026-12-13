# Rollback arm: `KeyError: 3` when a 4th request joins a 3-row MTP batch

## Result

The crash reproduced in an exact replay (same step order, seed and settings as the original run, rollback arm,
`max_concurrent_requests=8`, steps `short-4k:1 short-4k:4 short-4k:8 api-1k:4`), at the same point: the
first forward after "Lightning MTP batch activated for 3 sequences" and a 4th request joining.

**Observed** (diagnostic dump at the failing call, one layer cache):

    cache type        BatchQSAKVCache (kv_cache: BatchKVCache)
    queries / keys    (4, 16, 1, 256) / (4, 2, 1105, 256)
    stored decode pads  [8, 2, 8]            <- 3 rows
    left_padding        [8, 2, 8, 26]        <- 4 rows
    deferred tails      none

So the per-row fallback of the stock attention read a 3-entry pads list for 4 query rows: `row_outputs[3]` is missing.

## Cause

**Correction, 2026-12-13.** This section first said that mlx-vlm's batch-invariant verifier stores the decode pads on
every full-attention layer's cache. That was inferred from the dump and a unit test that set the attribute by hand, and
it is wrong: Qwen4 MTP verification runs the ordinary model forward (`mtp_forward` with `return_hidden=True`), which
never calls that setter.

**Observed on a tiny random-weight qwen4_exp model, driven only through the model's own forward and rollback** (not a
GPU run of the served model). The list reaches layers past the first through jundot/omlx#6364:

1. `BatchQSAKVCache.trim_right` keeps the rejected tokens as per-row tails.
2. On a forward the gathered arm declines (for example at short context), each full-attention layer realigns its own
   cache and rebuilds its mask (`_realigned_mask`). A left-padded decode step stores the list on that layer.
3. Later forwards refresh it on the first full-attention layer only, so after a join the other layers hold a shorter
   list than the batch.

With #6364, adding a row then raises `KeyError: 3`, the error above. The same script on upstream `5872dbca` (before
#6364) never puts the list on the second layer and does not raise.

## Which PR

**#6364**, by the above: the per-layer store is in code it adds. That explains why only the rollback arm
(base-next plus #6364 and #6341) crashed. An arm with #6341 and without #6364 was not run.

## Fix

In `qwen35_padded_row_attention.attention`, before any path reads them, delete the stored pads when they differ from
`cache.left_padding`. The values are compared on every call: a first version compared once per `left_padding` object,
which an in-place MLX `+=` gets past, and showed no measurable gain
(`results/raw/pads-check-cost.txt`). Tests in `tests/test_qwen35_padded_row_attention.py` of the PR reach the crash
through the model and cover both kinds of padding change.

## Not done

- The GPU replay after the fix (rollback arm, first version of the fix) finished without the error; it was not re-run on
  the current version, and its log is not in this repository.
- No split-arm GPU runs.
- The first CPU attempts at a model-level reproduction did not reach the path above; why was not examined.
