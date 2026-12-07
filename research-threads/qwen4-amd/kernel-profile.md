# Kernel profile: Qwen4-35B-A3B-FP8 on MI300X, decode and 8K prefill

**Status: measured 2026-12-07, first pass.** Which kernels a decode step and an 8K prefill chunk actually run, how long each takes,
and where that sits against the hardware. Labels follow [`EVIDENCE.md`](../../EVIDENCE.md). Setup, image and model are those of
[`baseline.md`](baseline.md). Rows: [`data/raw/profile/`](data/README.md#rawprofile) (`kernels-*.csv` per kernel,
`ops-*.csv` per op, `chain-decode1-a0-mtp0.csv` the ordered kernels of one step).

## Method

- **Tool: `rocprofv3 --kernel-trace`** (rocprofiler-sdk 1.3.5, in the image), with `--selected-regions` so only the profiled steps are
  recorded. The driver is an offline engine (`LLM`, single process, `max_num_batched_tokens` 8192, prefix caching off) that
  prefills `c` requests of 1024 random tokens, decodes until each has 8 tokens, then records 8 consecutive engine steps. The server's
  cudagraph mode (`FULL_AND_PIECEWISE`) is left on, so decode steps are graph replays; the trace records every kernel inside
  them. The prefill scenario records one step that prefills 8192 tokens. Each scenario runs twice (an unrecorded warmup first).
- Configs: AITER off and on x MTP off and k=1. Under MTP k=1 a step verifies 2 tokens per request (M = 2 x batch).
  Decode at c = 1, 8, 32. The ISL 8192 prefill uses one request.
- Per kernel: launches per step, time per step, average duration, VGPR/AGPR/LDS from the code-object metadata the trace carries,
  workgroup and grid size. Kernels are mapped to ops by name (rules in `scripts/baseline/analyze_profile.py`; first match wins).
- **Not collected:** hardware counters (MFMA utilization, `FETCH_SIZE`), occupancy beyond VGPR/LDS, and per-call GEMM shapes
  (M, N, K). The kernel names carry tile parameters, not shapes. The shape list for the trunk GEMMs is in
  [`data/raw/skinny-gemm/gemm-shapes-mtp0.jsonl`](data/raw/skinny-gemm/gemm-shapes-mtp0.jsonl) (captured by a teammate at the same
  dispatch point); a per-launch join of the two was not done; [`data/raw/profile/gemm-shapes.csv`](data/raw/profile/gemm-shapes.csv) joins shapes to the microbench times by (N, K) instead (14 shapes, calls per step, bandwidth fraction at M=1 and M=8).

**Measurement caveat (Measured).** The traced step spans 7.6 ms at c=1 (AITER off), while the same configuration serves at 5.8 ms
per token (`baseline.md`). The tracer adds time, so absolute microseconds below are upper bounds, and kernels sitting near 4 us
(the shortest durations recorded) may be floored by the tracer rather than by the kernel. Shares and launch counts are
less affected than durations. Everything here is a ranking input, not a prediction of a speedup.

## Per-op breakdown

Time is kernel-busy time per step in microseconds (launches per step in brackets), from `ops-*.csv`. "Kernel time" is the sum over
all kernels; "span" is first start to last end, which is shorter when kernels overlap.


**decode:1** (us per step; launches per step in brackets)

| op | a0-mtp0 | a1-mtp0 | a0-mtp1 | a1-mtp1 |
|---|---:|---:|---:|---:|
| dense_gemm | 2838 (485) | 2099 (329) | 3277 (472) | 2461 (314) |
| moe_gemm | 1247 (80) | 556 (80) | 1319 (82) | 682 (82) |
| moe_other | 1018 (160) | 726 (120) | 1024 (164) | 728 (123) |
| hc | 1117 (282) | 877 (204) | 1190 (291) | 1064 (212) |
| elementwise | 1236 (248) | 755 (168) | 1389 (287) | 958 (205) |
| gdn | 348 (60) | 329 (60) | 520 (90) | 515 (90) |
| qsa | 277 (52) | 284 (52) | 323 (57) | 323 (57) |
| other | 71 (16) | 701 (136) | 103 (22) | 759 (145) |
| ple_embed | 56 (7) | 57 (7) | 74 (10) | 60 (10) |
| norm | 9 (2) | 10 (2) | 14 (3) | 13 (3) |
| **kernel time/step** | 8224 (1394) | 6405 (1160) | 9247 (1481) | 7577 (1244) |
| span/step | 7608 | 7781 | 9463 | 8411 |

**decode:8** (us per step; launches per step in brackets)

| op | a0-mtp0 | a1-mtp0 | a0-mtp1 | a1-mtp1 |
|---|---:|---:|---:|---:|
| dense_gemm | 4043 (485) | 4081 (485) | 4439 (472) | 4463 (472) |
| moe_gemm | 1966 (80) | 1283 (80) | 2153 (82) | 1499 (82) |
| moe_other | 983 (160) | 746 (120) | 1479 (246) | 637 (82) |
| hc | 1188 (282) | 1208 (282) | 1267 (291) | 1293 (291) |
| elementwise | 1231 (248) | 834 (168) | 1123 (246) | 1443 (205) |
| gdn | 768 (60) | 763 (60) | 1031 (90) | 1046 (90) |
| qsa | 417 (52) | 423 (52) | 585 (57) | 591 (57) |
| other | 73 (16) | 737 (136) | 117 (22) | 595 (104) |
| ple_embed | 62 (7) | 64 (7) | 68 (10) | 56 (10) |
| norm | 9 (2) | 10 (2) | 14 (3) | 14 (3) |
| **kernel time/step** | 10750 (1394) | 10160 (1394) | 12291 (1522) | 11651 (1399) |
| span/step | 9861 | 9418 | 11507 | 10370 |

**decode:32** (us per step; launches per step in brackets)

| op | a0-mtp0 | a1-mtp0 | a0-mtp1 | a1-mtp1 |
|---|---:|---:|---:|---:|
| dense_gemm | 4273 (485) | 4326 (485) | 5114 (472) | 5111 (472) |
| moe_gemm | 2991 (80) | 2452 (80) | 4109 (82) | 3963 (41) |
| moe_other | 1466 (240) | 654 (120) | 1543 (246) | 668 (123) |
| hc | 1194 (282) | 1214 (282) | 1290 (291) | 1316 (291) |
| elementwise | 959 (209) | 1198 (169) | 1101 (247) | 1745 (206) |
| gdn | 1592 (60) | 1565 (60) | 2178 (90) | 2147 (90) |
| qsa | 667 (52) | 664 (52) | 1072 (57) | 1061 (57) |
| other | 69 (15) | 475 (95) | 118 (21) | 317 (62) |
| ple_embed | 67 (7) | 68 (7) | 86 (10) | 75 (10) |
| norm | 9 (2) | 9 (2) | 14 (3) | 14 (3) |
| **kernel time/step** | 13298 (1434) | 12637 (1354) | 16644 (1522) | 16436 (1358) |
| span/step | 12467 | 11425 | 15829 | 14750 |

**prefill:8192** (us per step; launches per step in brackets)

| op | a0-mtp0 | a1-mtp0 | a0-mtp1 | a1-mtp1 |
|---|---:|---:|---:|---:|
| dense_gemm | 62510 (485) | 65022 (485) | 64391 (471) | 65355 (471) |
| moe_gemm | 47139 (80) | 35151 (40) | 49655 (82) | 36071 (41) |
| moe_other | 12381 (240) | 2801 (200) | 12860 (246) | 2820 (205) |
| hc | 18577 (282) | 18597 (282) | 19266 (291) | 19289 (291) |
| elementwise | 4220 (275) | 2481 (174) | 4840 (299) | 2837 (197) |
| gdn | 35754 (120) | 31686 (120) | 40677 (120) | 30222 (120) |
| qsa | 48228 (42) | 49471 (42) | 55232 (46) | 54510 (46) |
| other | 13625 (202) | 5210 (182) | 14566 (204) | 5366 (185) |
| ple_embed | 970 (8) | 982 (8) | 996 (8) | 969 (8) |
| norm | 133 (2) | 131 (2) | 2374 (33) | 2362 (33) |
| **kernel time/step** | 243582 (1738) | 211574 (1537) | 264898 (1802) | 219846 (1599) |
| span/step | 246210 | 214192 | 268456 | 223021 |

Op names: `dense_gemm` BF16 trunk and LM head (`wvSplitK` skinny kernels at small M, hipBLASLt `Cijk_*` above); `moe_gemm` the two
expert GEMMs per layer; `moe_other` router top-k, activation quant, sort, sum; `hc` HyperConnection kernels; `elementwise` glue
(copies, fills, sigmoid, small Triton fusions); `gdn` Gated DeltaNet; `qsa` sparse attention and indexer; `other` includes AITER's
per-group activation quant and buffer fills when AITER is on.

## What the numbers say

1. **Decode at c=1 is count-bound before it is byte-bound (Measured launches; Derived reading).** 1394 launches per step (AITER off) or
   1160 (on), most of them 4 to 6 us. The trunk GEMM alone is 485 launches (329 on). Even with cudagraphs, a step of
   about 1,400 kernels at the tracer's ~4 us floor is about 5.6 ms of the 8.2 ms of kernel time. **Inferred:** fusing the
   small glue kernels would pay roughly in proportion to the launches removed; **not established:** how much of the 4 us is tracer.
2. **Dense GEMM is the largest op in every decode cell (31 to 40%).** AITER does not change it at c >= 8 (4043 vs 4081 us at c=8): the same 485
   `wvSplitK`/hipBLASLt launches run. At c=1 AITER removes 156 launches and 740 us, but the matching `other` bucket grows by 630 us
   (AITER's activation quant and buffer fills), so part of AITER's c1 gain on the trunk is offset.
3. **MoE GEMM is 15% at c=1 and grows with batch (22% at c=32).** AITER's CK kernel more than halves it at c=1 (1247 to 556 us) and
   at c=32 saves 540 us. In 8K prefill it is 47.1 ms (AITER off) vs 35.2 ms on.
4. **HC (14% to 9%) and elementwise glue (15% to 7%) together are about 29% of a c=1 step** and do not respond to AITER except
   through AITER's own HC kernels (`gr_skinny_*_hc4`, 877 vs 1117 us). These are the fusion candidates; the ordered chain
   is in `chain-decode1-a0-mtp0.csv`.
5. **MTP k=1 raises step time by 12 to 25%** (8.2 to 9.2 ms at c=1, 13.3 to 16.6 ms at c=32), with GDN (+50%) and QSA (+15 to +60%) growing most,
   since both process more rows per request. The dense GEMMs grow 15 to 20%. That is why MTP buys 1.4x at c=1 and nothing at c=32 (baseline.md).
6. **Prefill (8K, AITER off, 243 ms):** dense GEMM 26%, MoE GEMM 19%, QSA 20% (ten calls of 4.6 ms to
   `_qsa_sparse_paged_gqa_splitk_kernel`, the Triton fallback), GDN 15%, HC 8%. QSA and GDN are where the gfx942 paths differ most from gfx950.

## Roofline (Derived; stated assumptions)

MI300X peak HBM bandwidth taken as 5.3 TB/s. Bytes per step at c=1 are estimates from the checkpoint, not counters:
trunk BF16 weights 2.84 GB over 170 GEMMs and LM head 1.02 GB (from `gemm-skinny.md` and the model config); routed experts read 8 of 256
experts per token per layer, 3 x 2048 x 512 FP8 = 3.1 MB each, so 1.0 GB over 40 layers (shared experts, KV and GDN state
excluded).

| op at c=1, AITER off | bytes (est.) | measured time | achieved | share of peak |
|---|---:|---:|---:|---:|
| dense GEMM (trunk + LM head) | 3.9 GB | 2.84 ms | 1.4 TB/s | about 26% |
| MoE GEMM | 1.0 GB | 1.25 ms | 0.8 TB/s | about 15% |
| MoE GEMM, AITER on | 1.0 GB | 0.56 ms | 1.8 TB/s | about 34% |
| whole step, weights only | 4.9 GB | 8.2 ms (tracer) / 5.8 ms (served) | 0.6 to 0.85 TB/s | 11 to 16% |

The whole-step weight traffic would take 0.9 ms at peak, so the served step is about 6x above the memory floor. **Inferred:** the gap is
dominated by launch count and small-kernel inefficiency, not weight reads. **Not established:** per-kernel occupancy and MFMA
utilization (no counters taken). At 8K prefill, 8192 tokens x about 3 B active parameters x 2 FLOP is about 49 TFLOP in 243 ms, or roughly 0.2 PFLOP/s,
a small fraction of MI300X BF16 peak; the active-parameter count is an approximation, so treat this as an order of magnitude.

## Ranking for the next kernel work

By share at c=1 and gap to roofline (Derived from the tables above):

| rank | op | why | candidate |
|---|---|---|---|
| 1 | dense GEMM (`wvSplitK` + `Cijk`) | 31-40% in every decode cell, 26% of peak at c=1, unchanged by AITER at c >= 8 | tune the skinny/hipBLASLt choice per shape; fuse the 485 launches (`gemm-skinny.md`, `wvsplitk-m8.md`) |
| 2 | MoE GEMM + router/quant/sum | 15 + 12% at c=1, 22 + 11% at c=32; Triton config missing; AITER halves it at c=1 only | tuned configs for gfx942 (`fmoe-tune.md`); fuse router, quant, sum |
| 3 | HC + elementwise glue | about 29% at c=1 with about 530 launches | fuse chains between GEMMs (`hc-elementwise-fusion.md`) |
| 4 | GDN | 4% at c=1 but 12% at c=32, 15% of prefill, 50% more under MTP | AITER FlyDSL GDN path (JIT-compiles during inference today) |
| 5 | QSA (Triton fallback) | 3% at c=1, 5% at c=32, 20% of 8K prefill | gfx942 sparse-prefill kernel (`qsa-gfx942.md`) |

## Top kernels

Cumulative per-kernel tables for every scenario are in `kernels-*.csv`. Ten largest per case below (VGPR/AGPR and LDS from the code object).

**a0-mtp0 decode:1**

| % kernel time | launches/step | avg us | op | VGPR/AGPR | LDS B | kernel |
|---:|---:|---:|---|---|---:|---|
| 19.6 | 203 | 8.0 | dense_gemm | 56/48 | 65536 | `wvSplitK_hf_sml_<__hip_bfloat16, 64, 2, 16, 8, 2, 1>(int, int, int, int,` |
| 15.2 | 80 | 15.6 | moe_gemm | 68/4 | 0 | `fused_moe_kernel` |
| 12.7 | 241 | 4.3 | dense_gemm | 52/52 | 65536 | `wvSplitK_hf_sml_<__hip_bfloat16, 64, 1, 16, 8, 4, 1>(int, int, int, int,` |
| 5.1 | 40 | 10.5 | moe_other | 40/0 | 0 | `vllm::moe::topkGating<8, 256, 4, 16, 64, int, __hip_bfloat16, (vllm::moe` |
| 4.3 | 79 | 4.5 | hc | 28/4 | 0 | `_hc_combine_norm_kernel` |
| 4.1 | 81 | 4.2 | hc | 12/4 | 0 | `_hc_silu_kernel` |
| 4.1 | 81 | 4.1 | hc | 28/4 | 0 | `_hc_gate_mix_kernel` |
| 3.1 | 44 | 5.8 | elementwise | 12/4 | 0 | `at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int` |
| 2.9 | 40 | 6.0 | elementwise | 32/0 | 0 | `at::native::vectorized_elementwise_kernel<8, at::native::sigmoid_kernel_` |
| 2.8 | 40 | 5.9 | elementwise | 20/4 | 0 | `triton_poi_fused_mul_silu_slice_0` |

**a1-mtp0 decode:1**

| % kernel time | launches/step | avg us | op | VGPR/AGPR | LDS B | kernel |
|---:|---:|---:|---|---|---:|---|
| 19.8 | 125 | 10.1 | dense_gemm | 56/48 | 65536 | `wvSplitK_hf_sml_<__hip_bfloat16, 64, 2, 16, 8, 2, 1>(int, int, int, int,` |
| 10.1 | 163 | 4.0 | dense_gemm | 52/52 | 65536 | `wvSplitK_hf_sml_<__hip_bfloat16, 64, 1, 16, 8, 4, 1>(int, int, int, int,` |
| 6.9 | 78 | 5.7 | hc | 112/0 | 0 | `gr_skinny_down_hc4_h8192_np272_m1_g1_is4_w4_c2` |
| 6.5 | 80 | 5.2 | other | 56/0 | 0 | `_ZN5aiter37dynamic_per_group_scaled_quant_kernelIDF16bDB8_Li32ELi128ELb0` |
| 5.0 | 78 | 4.1 | hc | 40/0 | 0 | `gr_skinny_up_hc4_hs2048_r256_m1_g1_ls272_w4_wbf16` |
| 5.0 | 40 | 8.1 | moe_other | 32/0 | 0 | `aiter::opus_moe_sorting_entry<aiter::MoeSortingKernel<aiter::MoeSortingP` |
| 4.9 | 40 | 7.9 | moe_gemm | 84/4 | 8192 | `ck::kernel_moe_gemm<ck::GridwiseMoeGemmBlockScale<ck::tensor_layout::gem` |
| 3.8 | 40 | 6.0 | moe_gemm | 96/0 | 8192 | `_ZN2ck15kernel_moe_gemmINS_25GridwiseMoeGemmBlockScaleINS_13tensor_layou` |
| 3.4 | 40 | 5.4 | other | 8/0 | 0 | `__amd_rocclr_fillBufferUnAligned` |
| 3.3 | 40 | 5.4 | moe_other | 24/0 | 0 | `aiter::topk_gating_kernel_prefill<hip_bfloat16, float, 256, true, 2, 1>(` |

**a0-mtp0 decode:32**

| % kernel time | launches/step | avg us | op | VGPR/AGPR | LDS B | kernel |
|---:|---:|---:|---|---|---:|---|
| 22.5 | 80 | 37.4 | moe_gemm | 68/4 | 0 | `fused_moe_kernel` |
| 10.7 | 30 | 47.2 | gdn | 20/132 | 0 | `fused_recurrent_gated_delta_rule_packed_decode_kernel` |
| 9.9 | 161 | 8.2 | dense_gemm | 72/8 | 33792 | `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x512_MI16x16x1_SN_LD` |
| 8.0 | 31 | 34.4 | dense_gemm | 128/16 | 43008 | `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x32x128_MI16x16x1_SN_L` |
| 3.8 | 80 | 6.3 | dense_gemm | 72/8 | 33792 | `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x512_MI16x16x1_SN_LD` |
| 3.3 | 81 | 5.4 | dense_gemm | 56/8 | 18432 | `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT32x32x128_MI16x16x1_SN_LD` |
| 3.2 | 40 | 10.8 | moe_other | 40/0 | 0 | `vllm::moe::topkGating<8, 256, 4, 16, 64, int, __hip_bfloat16, (vllm::moe` |
| 3.0 | 10 | 39.5 | qsa | 24/128 | 0 | `_qsa_sparse_paged_gqa_splitk_kernel` |
| 2.8 | 81 | 4.7 | hc | 12/4 | 0 | `_hc_silu_kernel` |
| 2.8 | 79 | 4.7 | hc | 28/4 | 0 | `_hc_combine_norm_kernel` |

**a0-mtp0 prefill:8192**

| % kernel time | launches/step | avg us | op | VGPR/AGPR | LDS B | kernel |
|---:|---:|---:|---|---|---:|---|
| 19.4 | 80 | 589.2 | moe_gemm | 20/132 | 0 | `fused_moe_kernel` |
| 18.8 | 10 | 4582.4 | qsa | 112/128 | 0 | `_qsa_sparse_paged_gqa_splitk_kernel` |
| 8.9 | 30 | 723.8 | gdn | 96/128 | 0 | `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` |
| 8.7 | 31 | 684.4 | dense_gemm | 48/320 | 61440 | `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x192x64_MI16x16x1_SN_L` |
| 3.8 | 79 | 118.6 | hc | 28/4 | 0 | `_hc_combine_norm_kernel` |
| 3.7 | 40 | 223.1 | dense_gemm | 88/352 | 65024 | `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x224x64_MI16x16x1_SN_L` |
| 3.5 | 30 | 287.7 | gdn | 108/4 | 0 | `chunk_fwd_kernel_o` |
| 3.4 | 81 | 102.4 | dense_gemm | 112/128 | 25600 | `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x256x32_MI16x16x1_SN_L` |
| 3.3 | 80 | 102.0 | dense_gemm | 24/168 | 55296 | `Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT96x96x128_MI16x16x1_SN_LD` |
| 3.0 | 81 | 89.5 | hc | 28/4 | 0 | `_hc_gate_mix_kernel` |
## Not established

- Per-shape GEMM efficiency (no M, N, K joined to kernels), MFMA utilization and occupancy (no counters).
- The tracer's effect on short kernels (about 30% on the step total; unknown per kernel).
- Anything about AITER on with MTP in serving (profiled, not served), TP=2, or contexts beyond 8K.
