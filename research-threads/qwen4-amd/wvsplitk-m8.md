# BF16 skinny GEMMs on gfx942: wvSplitK for 6-8 rows and a YTILE-1 bf16 tile

**Result, 2026-12-07.** On the official FP8 checkpoint, routing Qwen4's BF16 dense GEMMs through vLLM's own
`wvSplitK` kernel with a different tile, and extending it from 5 to 8 rows, cut decode TPOT with MTP off by:

- **2.0% at c=1** (4.592 → 4.502 ms);
- **1.1% at c=8** (8.206 → 8.114 ms).

That is matched in time: one GPU, one server at a time, arms alternated, 3 reps each (**Measured**). GSM8K did not
move (0.8506 → 0.8522, McNemar p = 0.94). The change is a candidate vLLM kernel PR. Its draft is on
branch `rocm/gfx942-wvsplitk-6to16` of the vLLM fork, uncommitted and not submitted. Data is in
[`data/raw/skinny-gemm/`](data/raw/skinny-gemm/), described in [`data/README.md`](data/README.md#rawskinny-gemm).
Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).

## Why

- Dense BF16 GEMMs are 35% of decode kernel time at c=1, the largest op class (baseline-runner's profile, 485
  launches per step).
- **Observed (eager run, `gemm-shapes-*.jsonl`).** The 485 launches cover 15 shapes. Beyond the 7 trunk projections
  there are:
  - the two hyper-connection GEMMs, 8192×256 and 272×8192, 161 calls per step;
  - the router, 256×2048;
  - the shared-expert gate, 1×2048;
  - the GDN `in_proj_ba`, 64×2048;
  - the lm_head.
- **Observed in source.** vLLM's ROCm dispatch sends 1–5 rows to `wvSplitK` and 6 or more to hipBLASLt.
  - No `gfx942,304` BF16 rows exist for these shapes in AITER's tuned table.
  - vllm#67270 (`tgemm` on gfx942) and its ROCm/aiter#7893 rows target another model at TP4. Even there, 316 of
    418 rows fell back to torch.
  - Open wvSplitK row-extension PRs cover gfx950 (vllm#71934, N=6) and gfx1100 (vllm#69879, 6–8 rows). None
    covers gfx942.

## Kernel sweep (Measured; HIP graph over ≥ 2 GiB of weight copies, cold MALL)

- **hipBLASLt at 6–8 rows.** It costs up to 2× the 5-row `wvSplitK` time (router 3.5 → 5.5 µs, shared-expert gate
  2.8 → 6.3 µs). `wvSplitK`, built with cases 6–16 from vLLM's unmodified kernel templates, grows slowly with rows.
  It beats hipBLASLt:
  - up to 8 rows on weights of at most 8M elements;
  - up to 6 rows on larger ones;
  - never when K < 512 or when K×N exceeds LDS (32K bf16 elements);
  - never at 16 rows.
- **Tile.** On gfx942 bf16, YTILE 1 (UNRL 4 up to 4 rows, UNRL 2 above) is 4–19% faster than vLLM's current YTILE
  2/3/4 choice on K ≥ 2048 weights of up to 16384 rows (for example `qkv_proj` 9216×2048 at 1 row: 13.5 → 10.9 µs).
  It is slower on the K=256 hyper-connection GEMM and on the lm_head, which keep the current tile.
- **UNRL 4 at 6–8 rows spills.** It is 3–5× slower than hipBLASLt, so the 6–8-row tile must be UNRL 2. A first
  version of the draft would have sent small-M shapes there. The sweep of the compiled draft caught it.
- **Wrong results.** YTILE 2/4 gave wrong results on 25 partial-tile cases in the standalone sweep (output rows not
  a multiple of YTILE). vLLM's current rule never selects those, and neither does the draft.
- **The compiled draft** (`wvsplitk-upstream-patched.jsonl`), summed over the per-step call mix, against the image's
  current dispatch:
  - −3.6% of dense-GEMM time at 1 row, −2.1% at 4 rows;
  - −14.8% at 6 rows, −9.3% at 8 rows;
  - no shape slower by more than 3% except `o_proj` at 8 rows (+0.38 µs, 3.7%);
  - the lm_head unchanged.
- **Observed: padding.** Under CUDA graphs only the padded batch sizes run (1, 2, 4, 8, ...), so 6 and 7 rows
  occur only outside graphs. The routing log of the served model confirms it: the overlay fired at 1, 2, 4 and 8
  rows, plus 6 for the lm_head outside graphs.

## End to end (Measured)

The prototype is an overlay of the image's `utils.py` (fork commit `ba9e2626801f`, pointer in
[`scripts/skinny-gemm/overlay.md`](scripts/skinny-gemm/overlay.md); sha256 prefix `b6d316ac9d42b22a`) that calls a standalone build of the same kernels. Both arms mount it, and only
`VLLM_Q4_SKINNY` differs. Setup: AITER on (the official model's faster setting; on gfx942 the BF16 dense path is
the same with AITER on or off), input 1024, output 256, `--ignore-eos`, 32 prompts at c ≤ 2 and 64 at c=8.

| cell | off (3 reps) | on (3 reps) | on/off |
|---|---|---|---|
| MTP off, c=1 | 4.590 / 4.590 / 4.597 | 4.507 / 4.493 / 4.505 | **0.980** |
| MTP off, c=8 | 8.177 / 8.231 / 8.210 | 8.082 / 8.107 / 8.152 | **0.989** (on lower in all 3 pairs) |
| MTP k=3, c=1 | 3.471 / 3.109 / 3.523 | 3.522 / 2.990 / 3.480 | 0.989 (pairs mixed) |
| MTP k=3, c=2 | 4.999 / 4.127 / 4.917 | 4.612 / 3.741 / 4.494 | 0.915 (on lower in all 3 pairs) |

- **MTP cells: not established as kernel gains.** Draft acceptance moved between arms by up to 5% per rep
  (`e2e-mtp-acceptance.csv`; mean acceptance length 2.07–2.38), and TPOT under MTP scales with it. Random-token
  prompts make acceptance sensitive to any numerics change. The c=2 ratio (8 verify rows) is therefore not
  attributable to the GEMMs alone.
- **Inferred: the c=8 gain is smaller than the bench predicts.** The bench predicts about 9% of dense-GEMM time at
  8 rows, but e2e gives 1.1% of TPOT. At c=8, attention and MoE take a larger share of the step, and the bench
  overstates serving gaps (as in `gemm-skinny.md`). Not isolated.
- **Quality (Measured).** GSM8K 5-shot, 1,319 questions, both arms with the overlay mounted, AITER on: 0.8506 off,
  0.8522 on; 92 against 94 discordant questions, p = 0.94. Harness: lm_eval 0.4.13 `gsm8k`, 5-shot, greedy,
  `local-completions` without a chat template, `num_concurrent` 16, `flexible-extract` filter
  (`scripts/skinny-gemm/gsm8k_ab.sh`). This is a different scorer from the repository's own GSM8K harness (`evals.run`,
  thinking off, max 1,024 tokens, n=400), which gives 0.975 on the same checkpoint with AITER on
  ([`shared-expert-fp8.md`](shared-expert-fp8.md), `data/raw/shared-fp8/eval.jsonl`). The two
  absolute levels are not comparable; only the paired difference within one harness is. Greedy-token agreement on random prompts could not
  separate the arms: off against off agreed on only 2/16, diverging at token 0.

## Limits

- The e2e arm ran the standalone build, not the compiled draft. The draft was checked only at kernel level, where it
  reproduces the prototype's tile choices and timings.
- "Current" in the kernel comparisons is the image's own build of `wvSplitK` (upstream `5aea30579`), not current
  main.
- The draft gates on gfx942 and bf16 only. fp16, gfx90a and the K > LDS at ≤ 5 rows case (where hipBLASLt beats
  `wvSplitK` on the K=8192 shapes) are untouched.
- Before it could go upstream, the PR still needs:
  - tests in `tests/kernels/quantization/test_rocm_skinny_gemms.py` for 6–8 rows;
  - a full-build e2e;
  - coordination with vllm#69879, which edits the same switch.
