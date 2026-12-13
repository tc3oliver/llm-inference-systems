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

**Inferred from the dump and the code, with a unit test that reproduces the exception:** mlx-vlm's batch-invariant
verifier stores the decode pads on every full-attention layer's cache (`_set_qwen3_5_decode_left_padding`). The
qwen4_exp text forward never calls that setter; its mask builder clears or refreshes the attribute only on the first
full-attention layer. When a row joins, the other layers keep the old list, and the stock attention prefers the stored
list over `cache.left_padding`.

A same-size change of the batch (a row leaves, another joins before the next forward) would leave stale pads of the
right length and wrong values; that case is not tested and would not raise.

## Which PR

**Not established.** The unit test also fails on the base-next worktree without #6364 or #6341, so the stale-pads
hazard is not specific to the rollback arm at the cache level. Why only the rollback arm crashed in the runs made
(the rollback arm's rounds 1 and 2 logged the same `KeyError`, the base-next rounds 1 and 2 did not) was not isolated: the split
arms (#6364 only, #6341 only) were not run on the GPU. A first run of a shorter step list did not crash, and
the crash needs the join to land on a decode forward after a verifier forward.

## Fix

In `qwen35_padded_row_attention.attention`, before delegating to the stock attention, delete the stored pads when they
differ from `cache.left_padding`. Test: `test_decode_pads_left_by_the_verifier_do_not_outlive_a_join` (raises
`KeyError: 3` before the change, passes after). The existing `qwen35_padded_row_attention` and
`qwen4_qsa_deferred_realign` tests pass (37).

## Not done

- No post-fix GPU replay.
- No split-arm GPU runs.
- CPU tests with real model-level joins (plain and QSA caches, with and without a re-merge) did not reproduce on
  their own; the reproduction needs the verifier's all-layer store.
