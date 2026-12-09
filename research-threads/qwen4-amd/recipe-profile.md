# Decode profile of the recipe configuration (AITER on, MTP3) on MI300X

**Status: measured 2026-12-08.** [`kernel-profile.md`](kernel-profile.md) profiled AITER off/on and MTP k=1 on an older image.
This page profiles what the recipe (vllm#72457) users actually run: nightly image `899943466f2d`
(vLLM 0.35.0rc1.dev376, AITER 0.1.30.post2), `VLLM_ROCM_USE_AITER=1`, MTP with 3 speculative tokens and an FP8 draft
`lm_head`, prefix caching on, `--max-model-len auto`, no `--monokernel`. Rows: [`data/raw/recipe-profile/`](data/README.md#rawrecipe-profile-decode-profile-of-the-recipe-configuration-aiter-on-mtp3-mi300x).
Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).

## Method

- **Kernels:** `rocprofv3 --kernel-trace --selected-regions` around 8 consecutive engine steps of an offline engine (`LLM`, one
  process). CUDA graphs are on as served, so every step is a graph replay and the trace records the kernels inside it.
  Decode at c=1 and c=8 (1,024-token prompts cut from ordinary text, so MTP acceptance is that of text and not of random tokens),
  warmed up before. Buckets use the rules of `scripts/baseline/analyze_profile.py`, the same names as `kernel-profile.md`.
- **Arms:** MTP3 and MTP off, run back to back on the same GPU in one lease. Per engine step with MTP3 the trace holds the target
  verify pass and the three draft passes.
- **Untraced steps:** before each traced window the driver times 16 steps without the tracer.
- **Served:** the recipe's own flags (`vllm serve`, Rust frontend), arms MTP3 and off alternating A B A B A B on one GPU, one
  server at a time, c=1 (32 prompts) and c=8 (64), on two datasets. Request counts per cell were checked against the server's counter.

## Where a step goes

Untraced engine step, offline driver (**Measured**), against the traced window and the kernel sum (**Observed**):

| | c=1 off | c=1 MTP3 | c=8 off | c=8 MTP3 |
|---|---:|---:|---:|---:|
| untraced step, ms | 4.58 | 7.30 | 8.11 | 11.50 |
| traced step, ms | 5.64 | 8.39 | 9.43 | 13.01 |
| kernel time per step, us | 6,458 | 9,200 | 11,129 | 15,466 |
| first-to-last-kernel span, us | 5,908 | 8,646 | 9,585 | 13,196 |
| launches per step | 1,176 | 1,364 | 1,410 | 1,568 |
| tokens per request per step | 1 | 2.63 | 1 | 2.13 |
| untraced us per token | 4,580 | 2,781 | 8,110 | 5,391 |
| kernel us per token | 6,458 | 3,505 | 11,129 | 7,250 |

The kernel sum is 1.2x to 1.4x the untraced step, so the tracer inflates durations. Shares and launch counts are the ranking input; absolute
microseconds are upper bounds. Served TPOT without the tracer: 4.61 ms (off, c=1) against 4.58 ms for the untraced offline step, 8.30 ms against
8.11 ms at c=8. Tokens per step come from 16 untraced steps (the 8 traced ones give 2.75 and 2.19).

### Op buckets (us per step, launches in brackets; share of kernel time)

| op | c=1 off | c=1 MTP3 | c=8 off | c=8 MTP3 |
|---|---:|---:|---:|---:|
| dense_gemm | 2,076 (329) 32% | 3,045 (350) 33% | 4,040 (485) 36% | 5,090 (512) 33% |
| moe_gemm | 566 (80) 9% | 1,045 (86) 11% | 1,693 (80) 15% | 3,171 (86) 21% |
| elementwise | 810 (169) 13% | 1,049 (216) 11% | 1,535 (169) 14% | 2,429 (218) 16% |
| hc | 856 (204) 13% | 1,273 (228) 14% | 1,178 (282) 11% | 1,314 (309) 9% |
| moe_other | 757 (120) 12% | 751 (129) 8% | 725 (120) 7% | 652 (129) 4% |
| other | 718 (151) 11% | 841 (176) 9% | 690 (151) 6% | 731 (136) 5% |
| gdn | 323 (60) 5% | 640 (90) 7% | 769 (60) 7% | 1,202 (90) 8% |
| qsa | 276 (52) 4% | 441 (67) 5% | 427 (52) 4% | 768 (67) 5% |
| sampler, norm, rope, ple | 76 (11) | 114 (22) | 73 (11) | 105 (24) |

### What MTP3 adds (kernel us per step, MTP3 minus off)

| op | c=1 | c=8 |
|---|---:|---:|
| dense_gemm | +969 | +1,050 |
| moe_gemm | +479 | +1,478 |
| gdn | +317 | +433 |
| hc | +417 | +136 |
| elementwise | +239 | +894 |
| qsa | +165 | +341 |
| other and the rest | +156 | -8 |
| **total** | **+2,742 (+42%)** | **+4,337 (+39%)** |

The verify step feeds 4 rows per request, so GEMMs change shape: the `wvSplitK` skinny kernels run their 4-row variants, and
the hipBLASLt GEMMs (`Cijk_...`) take the larger M at c=8. Launches grow by 188 (c=1) and 158 (c=8): the single MTP layer runs
three times (one MoE layer is 6 more grouped-GEMM launches, 86 against 80), and the GDN layers swap
`fused_rearrange_sigmoid_gated_delta_rule_update_kernel` for `_gdn_mtp_update_kernel` with 30 extra launches. The GDN update kernel
is 358 us per step at c=1 and 905 us at c=8, against 180 and 622 for the non-speculative kernel. The split between the verify pass and the
drafter passes was not separated in the trace: **Not established**. At acceptance of about 2.6 tokens per step the kernel time per token falls by
46% at c=1 and 35% at c=8, so the extra work is paid back in this configuration (**Derived**).

## Served TPOT (Measured, matched in time)

Median of three, ms per output token, A B A B A B; MTP3 against off:

| dataset | c | MTP3 | off | ratio | MTP3 per pair | off per pair |
|---|---|---:|---:|---:|---|---|
| natural text | 1 | 3.986 | 4.614 | 0.86 | 3.970, 3.986, 4.090 | 4.610, 4.614, 4.619 |
| natural text | 8 | 7.975 | 8.301 | 0.96 | 7.905, 8.015, 7.975 | 8.305, 8.301, 8.280 |
| random tokens | 1 | 3.314 | 4.625 | 0.72 | 3.314, 3.192, 3.373 | 4.613, 4.625, 4.631 |
| random tokens | 8 | 7.195 | 8.274 | 0.87 | 6.445, 7.195, 7.221 | 8.274, 8.298, 8.263 |

No cell failed a request. The pooled mean acceptance length of the MTP3 servers is 1.93 to 2.02 tokens per step (all four cells of a server
together), lower than the 2.6 of the offline driver's prompts. Served MTP3 TPOT times that length gives about 8 ms per step at c=1, against 7.3 ms untraced
offline; the frontend and scheduler gaps are not in the offline number. Random tokens give a higher gain than text here, a property of what the model writes after random
prompts that was not examined: use the text rows for decisions.

## Candidates of at least 5% of the step on the default path (MTP3)

Single kernels, share of kernel time at c=1 / c=8. A bucket is shown where no one kernel reaches 5%.

| kernel | c=1 | c=8 |
|---|---:|---:|
| `wvSplitK_hf_sml_` 4-row variants, three tile configs (dense trunk GEMMs, 102+169+30 launches) | 8.4%, 7.8%, 5.6% | not in top list (hipBLASLt takes over) |
| hipBLASLt `Cijk_..._MT16x16x512` (173 + 92 launches) and `MT128x32x128` (31) | below 5% | 9.3% + 3.8%, 7.0% |
| CK `kernel_moe_gemm` block-scale, stage 1 and stage 2 (43 launches each) | 6.8%, 4.3% | 13.2%, 6.9% |
| `gr_skinny_down_hc4_..` (HC down, 79 launches); `_hc_*` kernels at c=8 | 7.3% | 8.5% bucket |
| FP8 hipBLASLt `Cijk_F8NBS_..MT128x16x256` (3 launches: the draft head or the unembedding) | 5.0% | 3.1% |
| `at::native` BF16 `MulFunctor` elementwise (43 launches) | 1.9% (4.0 us each) | 7.9% (28 us each) |
| `_gdn_mtp_update_kernel` (30 launches) | 3.9% | 5.8% |
| bucket `elementwise` (many small kernels) | 11% | 16% |

The BF16 multiply is the one whose cost grows with batch: 4 us per launch at c=1 and 28 us at c=8, 43 launches per step (one per
layer), next to 43 sigmoid launches (2.8% at c=8). That pairing is consistent with the shared-expert gate (sigmoid of a gate, then multiply), which
is **Inferred** from names, launch counts and the grid size only; the call site was not traced. [`moe-glue.md`](moe-glue.md) covers the
shared-expert fusion on the older image. The `wvSplitK` rows at c=1 are the family [`wvsplitk-m8.md`](wvsplitk-m8.md) retuned for 6 to 8 rows; whether its
parameters help the 4-row MTP variants was not measured here.

## Scripts and the natural-text prompts

[`scripts/recipe-profile/`](scripts/recipe-profile/): `profile_recipe.py` (offline driver), `prof_arm.sh` and `prof_both.sh` (the two traced arms
on one GPU), `analyze_profile.py` (bucketing), `abab.sh` (served ABABAB) and `make_nat.py`. Machine paths became environment variables (`LAB`,
`MODEL`, `CORPUS`, `IMAGE`, `GPU_DEV_ARGS` or the lease's `GPU_DOCKER_ARGS`), so these are sanitized copies of what ran: the checkpoint is
mounted at `/model` where the original runs mounted it at its host path, and nothing else differs.

`natural_text` is this repository's own research notes: the traced driver tokenizes the concatenated `*.md` files of the thread directory and
takes 1,024-token windows; the served dataset (`make_nat.py`) cuts 100 windows of 4,200 characters at seeded random offsets. They are not anyone
else's prompts or model output, and the generated prompt file is not committed.

## Limitations

- Offline engine, one process: no Rust frontend, no HTTP scheduler. The served TPOT rows carry that.
- The traced window is 8 steps per scenario and arm, one session, one GPU. Prompts are cuts of this thread's notes; acceptance (2.6
  tokens per step) is higher than the served runs' (about 2.0).
- Tracer inflation: the kernel sum is 1.2x to 1.4x the untraced step, and kernels near 4 us may sit on the tracer's floor.
- Verify and draft passes are not separated; the kernel names do not say which pass launched them.
- c=1 and c=8 only; no prefill, no long context (decode at about 1,100 tokens).
