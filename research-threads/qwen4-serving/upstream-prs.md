# Upstream pull requests from this thread

| PR | change | evidence | state (as of writing) |
|---|---|---|---|
| [jundot/omlx#6376](https://github.com/jundot/omlx/pull/6376) | drop stale decode pads after the batch rows change (Qwen4 MTP `KeyError` on a batch join; silent wrong pads on a same-size swap) | `experiments/rollback-keyerror.md` | closed 2026-12-14, not merged: the maintainer landed an equivalent fix (#6410, clears the stored pads on every layer at the start of each forward) and named us as co-author in the PR thread |
| [jundot/omlx#6377](https://github.com/jundot/omlx/pull/6377) | wait for an in-flight prefill instead of prefilling the same prompt head again (duplicate head prefill between concurrent agents) | `experiments/r12-inflight-prefix.md` | closed by us 2026-12-16: #6465 (the maintainer's, merged 2026-12-15) covers it; our workload was not re-run on it |
| [jundot/omlx#6382](https://github.com/jundot/omlx/pull/6382) | let fixed-depth batches park MTP when ordinary decode is faster (batched MTP verify slower than ordinary decode at ≥4 rows) | `experiments/decode-batch-profile.md` | closed by us (existing `mtp_adaptive_max_depth` covers the batch case; the change broke the `mtp_fixed_depth` contract) |

## Local full-suite notes (2026-12-13)

- **#6377 CI fix (a93dc2e9):** the first CI run failed 5 tests in `tests/test_vlm_mtp_chunked_prefill.py`. Its fake scheduler lacked the new `_store_prompt_early` hook; the fix adds the hook to the fake.
- **Local-only failures:** a local default-suite run on the #6377 head failed 33 GPU-path tests:
  - `test_qwen4_eager_dispatch` (23);
  - `test_prefill_helper` (6);
  - `test_qwen4_hc_fused` (2);
  - `test_qwen4_qsa_reserved_capacity` (1);
  - `test_scheduler_chunked_prefill` (1).

  The same 33 pass when run alone, on both the head and upstream `main` 5872dbca. CI did not fail them. They fail only inside a full local run, so they are not caused by the change; not investigated further.
- **#6377 external report (2026-12-13):** a user running it on an M5 Max posted a matched probe in the PR thread, with the
  second agent of each pair restoring cached tokens only with the change. Their run, not ours; output equality after the
  restore was not tested there.
