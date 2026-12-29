# Upstream pull requests

Every pull request this research sent to a runtime, with its state on the date in the
heading. Pages that discuss a PR keep their own wording, including "open at the time of
writing"; where they disagree with this table about the current state, the table is the
later check.

Last checked: **2026-12-28**, with `gh pr view`.

When a state changes, update the row here and the date above, then search the pages in the
last column for the PR number and fix their wording in the same commit
(`git grep -n '<number>' -- '*.md'`).

PRs not cited by any page in this repository are not listed.

## oMLX (`jundot/omlx`)

| PR | change | state | recorded in |
|---|---|---|---|
| [#3664](https://github.com/jundot/omlx/pull/3664) | route namespace tool groups through Responses | merged 2026-09-17 | [README](README.md#upstream) |
| [#3685](https://github.com/jundot/omlx/pull/3685) | keep SDPA256 prefill on the bounded route | merged 2026-09-24 | [README](README.md#upstream) |
| [#3746](https://github.com/jundot/omlx/pull/3746) | ANE minimum sequence-length guidance | merged 2026-09-21 | [README](README.md#upstream) |
| [#3756](https://github.com/jundot/omlx/pull/3756) | preserve the full static system/tool prefix | open | [README](README.md#upstream), [EVIDENCE](EVIDENCE.md) |
| [#3762](https://github.com/jundot/omlx/pull/3762) | per-request SpecPrefill overrides on `/v1/messages` | closed by bot 2026-11-26 | [README](README.md#upstream) |
| [#3792](https://github.com/jundot/omlx/pull/3792) | SpecPrefill note in the prefill-OOM requeue path | closed 2026-10-19 | [README](README.md#upstream), [EXP-003](experiments/exp-003-progressive-shadow-prefill/FINDINGS.md) |
| [#3793](https://github.com/jundot/omlx/pull/3793) | recover reusable prefix state during idle time | closed 2026-09-26 | [README](README.md#upstream), [RESEARCH](RESEARCH.md) |
| [#3811](https://github.com/jundot/omlx/pull/3811) | keep selected tokens at original positions on mRoPE VLMs | closed by bot 2026-11-26 | [README](README.md#upstream) |
| [#3840](https://github.com/jundot/omlx/pull/3840) | derive draft cache position from attention layers | merged 2026-09-24 | [draft cache reuse](research-threads/specprefill-draft-cache-reuse.md) |
| [#3842](https://github.com/jundot/omlx/pull/3842) | preserve draft recurrent state at cache boundaries | merged 2026-09-24 | [draft cache reuse](research-threads/specprefill-draft-cache-reuse.md) |
| [#3962](https://github.com/jundot/omlx/pull/3962) | reset the image decode cache between tests | closed by bot 2026-10-27 | [README](README.md#upstream) |
| [#3964](https://github.com/jundot/omlx/pull/3964) | recover reusable prefix state during idle time (resubmission) | closed 2026-10-12 | [README](README.md#upstream) |
| [#4461](https://github.com/jundot/omlx/pull/4461) | keep `manual_rope` output in the input dtype | open | [qwen4-mac](research-threads/qwen4-mac/FINDINGS.md) |
| [#5930](https://github.com/jundot/omlx/pull/5930) | `trust_remote_code` for the streamed oQe refine tokenizer | merged 2026-12-06 | [qwen4-mac](research-threads/qwen4-mac/README.md) |
| [#5998](https://github.com/jundot/omlx/pull/5998) | fused one-token and verify-window experts for grouped oQh | open | [qwen4-mac](research-threads/qwen4-mac/README.md) |
| [#6376](https://github.com/jundot/omlx/pull/6376) | drop stale decode pads after the batch rows change (Qwen4 MTP batch join) | closed 2026-12-14, not merged: the maintainer landed an equivalent fix (#6410, clears the stored pads on every layer at the start of each forward) and named us as co-author in the PR thread | [qwen4-serving](research-threads/qwen4-serving/upstream-prs.md) |
| [#6377](https://github.com/jundot/omlx/pull/6377) | wait for an in-flight prefill instead of prefilling the same prompt head again | closed by us 2026-12-16: #6465 (the maintainer's, merged 2026-12-15) covers it; our workload was not re-run on it | [qwen4-serving](research-threads/qwen4-serving/upstream-prs.md) |
| [#6382](https://github.com/jundot/omlx/pull/6382) | let fixed-depth batches park MTP when ordinary decode is faster | closed by us: `mtp_adaptive_max_depth` already gives batch parking; the change broke the fixed-depth contract | [qwen4-serving](research-threads/qwen4-serving/upstream-prs.md) |
| [#6000](https://github.com/jundot/omlx/pull/6000) | pin Qwen4 hyper-connection projections to a fused-kernel width | merged 2026-12-06 | [qwen4-compression](research-threads/qwen4-compression/gdn-uniform.md) |

## vLLM (`vllm-project/vllm`)

| PR | change | state | recorded in |
|---|---|---|---|
| [#72420](https://github.com/vllm-project/vllm/pull/72420) | gfx942 bf16 `wvSplitK` YTILE 1 tile, 6-8 rows | closed 2026-12-08, below the gain gate | [qwen4-amd](research-threads/qwen4-amd/wvsplitk-m8.md) (F59) |
| [#72424](https://github.com/vllm-project/vllm/pull/72424) | skip `num_warps=1` large-tile configs in MoE tuning | draft | [qwen4-amd](research-threads/qwen4-amd/fmoe-tune.md) |
| [#72433](https://github.com/vllm-project/vllm/pull/72433) | Qwen4 FP8 MoE Triton config for MI300X | closed 2026-12-08, not the default path | [qwen4-amd](research-threads/qwen4-amd/fmoe-tune.md) (F49) |
| [#72457](https://github.com/vllm-project/vllm/pull/72457) | verify the Qwen4-35B-A3B FP8 recipe on MI300X and MI325X | open, ready for review | [qwen4-amd](research-threads/qwen4-amd/FINDINGS.md) (F52, F53) |
| [#77345](https://github.com/vllm-project/vllm/pull/77345) | DSv4.1: do not build mono decode kernels while serving | open | [deepseek-v41-amd](research-threads/deepseek-v41-amd/FINDINGS.md) (F5, F10) |
| [#78336](https://github.com/vllm-project/vllm/pull/78336) | route DeepSeek-V4.1 image tokens with `bias_vl` in the AITER W4A16 MoE | open | [deepseek-v41-amd](research-threads/deepseek-v41-amd/FINDINGS.md) (F23) |

## AITER (`ROCm/aiter`)

| PR | change | state | recorded in |
|---|---|---|---|
| [#9383](https://github.com/ROCm/aiter/pull/9383) | skip gfx942 block-scale stage-1 split-K above one padded token | open, ready for review | [qwen4-amd](research-threads/qwen4-amd/FINDINGS.md) (F51, F59, F60) |
| [#9384](https://github.com/ROCm/aiter/pull/9384) | FlyDSL QSA sparse prefill: head-major packed K/V for HK>1 on gfx942 | draft | [qwen4-amd](research-threads/qwen4-amd/qsa-gfx942.md) (F52, F56) |
| [#9419](https://github.com/ROCm/aiter/pull/9419) | 304-CU MI300X entry in the QSA sparse prefill calibration | draft | [qwen4-amd](research-threads/qwen4-amd/qsa-gfx942.md) (F52, F56) |
