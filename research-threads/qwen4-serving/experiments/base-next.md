# base-next: candidate runtime bases for the A/B

Written 2026-12-12. This file records how two candidate runtime bases were assembled and checked. It contains no
benchmark result; the A/B itself is in `results/`.

## What the arms are

| Arm | Source | Purpose |
|---|---|---|
| production base | upstream `main` at `546aa681` plus jundot/omlx#5998 | the deployed runtime; the control |
| base-next | upstream `main` at `5872dbca` plus #5998 | tests what a rebase onto current upstream is worth: picks up #6199 (fused batched GDN verify), #6170 (MTP head priming) and #6244 (compact MTP prefix snapshots), which the production base lacks |
| base-next-rollback | base-next plus #6364 and #6341 | adds the open fix for ragged MTP rollback on qwen4_exp (issue #5952) and the mixed-batch realign guard |

#5998, #6364 and #6341 were open at the time of writing. See `upstream-audit.md` for their state and for why #6015
and #6079 (QSA KV quantization) are not in these arms: #6015 conflicts with #6364 in `qwen4_exp/language.py`, and
#6015 with #6079 in six files.

## How they were assembled

- base-next: `git merge --no-ff` of the #5998 head onto `5872dbca` (clean). The #5998 branch carries a merge commit
  of its own, so a commit-by-commit cherry-pick fails on it and the release build script's cherry-pick step would
  refuse this patch on this base; a merge, or a squash, is what works.
- base-next-rollback: cherry-pick of the three commits of #6364 and #6341 onto base-next (clean).
- Both are plain git worktrees of the oMLX fork on branches `exp/base-next` and `exp/base-next-rollback`.

## How they are built

Each worktree has its own Python 3.11 venv and an editable install with the native kernels, following the steps of
the production release build (the release directory itself is never written):

1. Resolve the dependency set from the base's `pyproject.toml` (with the `grammar` extra), Python 3.11. The result
   pins `mlx==0.32.5`, `mlx-metal==0.32.5`, and the same `mlx-lm`, `mlx-vlm` revisions as the production lock.
2. Install it, then re-pin every VCS requirement with `--no-deps` (a plain install silently drifts them).
3. `OMLX_WITH_CUSTOM_KERNEL=1` editable install: builds the attention and oQh `_ext` modules and their metallibs.
4. Diff `pip freeze` against the lock: identical on both venvs.

## How the runner selects an arm

`benchmarks/bench-run.sh` already takes `BENCH_OMLX_BIN` (the `omlx` entry point) and `BENCH_PYTHON`; settings and
state still come from `BENCH_RELEASE_DIR`. For an arm, set both to the worktree venv:

    BENCH_OMLX_BIN=<worktree>/.venv/bin/omlx  BENCH_PYTHON=<worktree>/.venv/bin/python

The runner's env record must take the source commit from the arm's own worktree, not from the release directory,
or every arm is labelled with the production sha. That change belongs to the runner owner.

## Verification

Unit tests: `tests/test_qwen4*`, `test_scheduler*`, every `test_*mtp*`, `test_qwen35_moe_routed_decode`,
`test_qwen35_*realign*`, `test_qwen35_padded_row_attention` and `test_mlx_vlm_qwen4_exp_compat`.
A unit test is not a measurement: passing says the implementation matches its assertions, nothing about speed or
memory on this machine.

Results as of 2026-12-12:

- Both venvs built; `pip freeze` is identical to the lock, kernels (`attention`, `oqh` `_ext` and metallib) present,
  `import omlx` resolves to each worktree, mlx 0.32.5.
- Capability check (production release tool, `--require oqh`), both worktrees: exit 0. The attention, lowbit, oqh,
  quant_matmul and sparse_index kernels are built and the oQh native call returns the right answer.
- Unit tests, run once through the GPU queue on the default device (about 45 s each):
  base-next 2418 passed, 273 skipped, 0 failed; base-next-rollback 2432 passed, 273 skipped, 0 failed.
  The 14 extra passes are the tests #6364 and #6341 add. The skips are the suite's own and were not examined.
- An earlier run forced onto the MLX CPU device is not a result: GPU-kernel tests fail there and one test crashed
  the interpreter, which says nothing about the patches. It was discarded.
- These pass counts show the implementations match their assertions. They are not a measurement of speed or memory.
