# Qwen4-35B-A3B on AMD MI300X (gfx942): thread index

**Article:** [https://meowcoder.com/study/261209-qwen4-mac-mi300x/](https://meowcoder.com/study/261209-qwen4-mac-mi300x/), published 2026-12-09, covers the Mac and MI300X tracks together. Where the article and these files disagree, the files here are correct.

The AMD track of [the Qwen4 intake](../qwen4-inference-optimization.md). Two lines run in
parallel: upstream runtime contributions (vLLM, AITER) and an optimized model for MI300X
deployment. The Mac track's results are in [`../qwen4-mac/`](../qwen4-mac/README.md) and
[`../qwen4-compression/`](../qwen4-compression/survey.md); none of them is assumed to hold here.

**Status: closed 2026-12-08 (F59).** No runtime direction left on the default path cleared the 3%
gate. The optimized-model line has no release on the F35 evidence (c=1 −3.8% against a 5% gate). The overall result is F53, corrected for natural text by
F54; upstream pull requests and their current states are in [`../../UPSTREAM.md`](../../UPSTREAM.md).

**[`FINDINGS.md`](FINDINGS.md) is the running log of results**, each with its evidence label and
what it could feed (article, OSS model, upstream).

Setup: 8x MI300X (gfx942), `Qwen/Qwen4-35B-A3B-FP8` revision `4d35041f`, image
`vllm/vllm-openai-rocm:qwen4` with the gfx942 native-extension overlay in
[`runtime/`](runtime/Dockerfile.gfx942) (see F1 in the findings). F32 found that the upstream nightly ROCm
image carries gfx942 code; later findings name the image they ran on.

| file | what | status |
|---|---|---|
| [`upstream-survey.md`](upstream-survey.md) | upstream PRs/issues and open gfx942 gaps, checked 2026-12-07 | desk survey |
| [`hf-model-survey.md`](hf-model-survey.md) | Hub checkpoints, gfx942 kernel coverage, release candidates | desk survey |
| [`dispatch-map.md`](dispatch-map.md) | op-by-op kernel dispatch, gfx942 vs gfx950, from source | source read |
| [`gap-feasibility.md`](gap-feasibility.md) | AITER GDN wiring and fMoE tuned rows: what each needs | source read |
| [`baseline.md`](baseline.md) | smoke, correctness, perf matrix, fallback inventory | measured |
| [`kernel-profile.md`](kernel-profile.md) | per-step kernel profile, decode and prefill, AITER off/on, MTP | measured |
| [`quality-instrument.md`](quality-instrument.md) | KL instrument on AMD, noise floor, component bytes | done |
| [`fp8-trunk.md`](fp8-trunk.md) | all-FP8-trunk checkpoint arm | dropped ([`DECISION-fp8-trunk.md`](DECISION-fp8-trunk.md)) |
| [`fmoe-tune.md`](fmoe-tune.md) | AITER and Triton MoE tuning A/B on gfx942; emsort bug | measured (AITER rows negative; Triton TP1 config c=1 TPOT -9.7%, vllm#72433 closed, F49) |
| [`gemm-skinny.md`](gemm-skinny.md) | trunk skinny GEMM paths, BF16 vs FP8 with quant counted | measured |
| [`wvsplitk-m8.md`](wvsplitk-m8.md) | gfx942 `wvSplitK` retune: YTILE 1, 6-8 rows; vllm#72420 (closed 2026-12-08, too small for a PR, F59) | measured, PR closed |
| [`moe-glue.md`](moe-glue.md) | MoE glue and AITER shared-expert fusion | measured |
| [`hc-elementwise-fusion.md`](hc-elementwise-fusion.md) | HC and elementwise chain at c=1 decode | measured (HC already fused) |
| [`hc-gemm-fusion.md`](hc-gemm-fusion.md) | one-launch HC site kernel vs the AITER pair | measured (correct, not faster) |
| [`moe-memset.md`](moe-memset.md) | owner and cost of the per-layer decode memset; split-K control | measured (no c=1 gain from removing it) |
| [`moe-router.md`](moe-router.md) | decode MoE router/sort/quant glue: ceiling, existing AITER paths, FlyDSL one-shot sort on gfx942 | measured (c=1 -2.2%, AITER PR candidate) |
| [`shared-expert-fp8.md`](shared-expert-fp8.md) | shared-expert-only block FP8 + AITER fusion, c=1/8/32, quality, memset owner | measured (c=1 -2.8%, below 3% gate) |
| [`combined-stack.md`](combined-stack.md) | stock vs AITER vs +wvSplitK vs +shared-FP8 fusion, c=1/8/32, MTP k=3, quality; line-B gate | measured (c=1 -3.8%, gate 5% not met) |
| [`mtp-variance.md`](mtp-variance.md) | MTP acceptance variance (AITER MoE nondeterminism) and the TTFT gap (lockstep artifact) | measured |
| [`recipe-profile.md`](recipe-profile.md) | recipe config (AITER on, MTP3) kernel profile and served TPOT, natural text vs random tokens | measured (F54) |
| [`aiter-other.md`](aiter-other.md) | owners of the AITER-on `other`/`elementwise` decode kernels; unexplained residual | trace attribution (F55, residual < 3%) |
| [`shared-expert-gate-e2e.md`](shared-expert-gate-e2e.md) | vllm#43190 fused shared-expert gate, e2e on the recipe config | measured (negative on the default path, F58) |
| [`article-notes.md`](article-notes.md) | outline for the study article, pointing at the findings that carry each number | notes; article published 2026-12-09 |
| [`qsa-gfx942.md`](qsa-gfx942.md) | FP8 indexer fnuz path (negative) and FlyDSL sparse prefill (prototype) | measured |

Data provenance and row counts: [`data/README.md`](data/README.md).

## Reproducing

The images and derived checkpoints this thread used are not kept; everything below is rebuilt
from public artifacts and this directory.

- **Images.** F1-F31 ran on `vllm/vllm-openai-rocm:qwen4` with the gfx942 native-extension
  overlay built from [`runtime/Dockerfile.gfx942`](runtime/Dockerfile.gfx942), tagged
  `vllm/vllm-openai-rocm:qwen4-gfx942` (the default image in `scripts/grade/serve_arm.sh`). Findings that
  ran on the upstream nightly name it; the recipe work used `nightly-899943466f2d…` (F32). Pull the base,
  then build the overlay; neither is cached here.
- **Checkpoints.** The derived arms are rebuilt from `Qwen/Qwen4-35B-A3B-FP8` revision
  `4d35041f`: trunk A and B by [`scripts/make_fp8_trunk.py`](scripts/make_fp8_trunk.py), the
  shared-expert FP8 arm by [`scripts/fusion/make_shared_fp8.py`](scripts/fusion/make_shared_fp8.py).
  None was published.
- **Runs.** Each topic page names its scripts under [`scripts/`](scripts/). The shell scripts
  that start containers require `GPU_DOCKER_ARGS`, the device flags a GPU lease exports. Every
  timing used in the findings ran with its GPU leased to one job; the one set that shared a GPU
  was discarded ([`fmoe-tune.md`](fmoe-tune.md)).
- **Upstream branches.** The code behind each pull request is on the PR itself; states are in
  [`UPSTREAM.md`](../../UPSTREAM.md).
