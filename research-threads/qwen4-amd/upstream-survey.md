# Upstream survey — Qwen4 on AMD ROCm, with gfx942 (MI300X) in focus

**Checked 2026-12-07.** vLLM `main` read at `978ffa43bafc`. Every row below is
**Observed**: it restates what an upstream page, PR body or source file said on
that date. None of it is a measurement made here. Speedups quoted from PR
bodies are the authors' claims, on their hardware, and are not reproduced.
PR states change daily; re-check before acting on any row.

Naming. In vLLM, `Qwen4-35B-A3B` (`qwen4_moe`) runs on the `qwen4_exp`
implementation that was written for `Qwen3.8-Flash-Next`
([vllm#71659](https://github.com/vllm-project/vllm/pull/71659)); ATOM does the
same ([ATOM#4160](https://github.com/ROCm/ATOM/pull/4160)). The code path is
shared, the shapes are not: the Flash-Next tracker lists E=513, top-11,
intermediate 640 ([vllm#59575](https://github.com/vllm-project/vllm/issues/59575)),
while AITER's Qwen4-35B-A3B rows use E=256, top-8, hidden 2048, intermediate
512 ([aiter#9326](https://github.com/ROCm/aiter/pull/9326)). **Inferred:**
shape-keyed tuning done for Flash-Next does not automatically apply to
Qwen4-35B-A3B. **Not established:** which Flash-Next gfx942 tunings already
cover Qwen4 shapes.

## vllm-project/vllm

| PR / issue | Title (short) | Author | State | Updated | What it changes | gfx942 |
|---|---|---|---|---|---|---|
| [#69266](https://github.com/vllm-project/vllm/pull/69266) | QSA FP8 K/V sparse attention as FP8 MFMA | mjkvaak-amd | open, 1 approval, merge conflict | 12-06 | QK as FP8 MFMA (hi+lo e4m3 query) with `--kv-cache-dtype fp8`; PV split on gfx950, V widened to FP16 on gfx942 | yes (MI325X numbers in body) |
| [#70211](https://github.com/vllm-project/vllm/pull/70211) | Tune Triton QSA indexer | mjkvaak-amd | open, approved by frida-andersson | 12-03 | scorer keeps index-head queries in registers; top-k past 384 rows on wide rows uses prefill top-k | yes (MI325X A/B, `test_qsa_amd.py` passes on gfx942) |
| [#72099](https://github.com/vllm-project/vllm/pull/72099) | [4/N] Fused GDN prefill under prefix caching | hongxiayang | open, approved | 12-07 | lets the fused FlyDSL GDN prefill emit prefix-cache checkpoints instead of falling back to Triton/FLA | **no** — fused prefill is gfx950-only |
| [#72279](https://github.com/vllm-project/vllm/pull/72279) | Quantizable HyperConnection projections | kirillbilchenko | open, no review | 12-06 | HC linears get `quant_config`; fixes fused-shard checks; base for #72110 (FP8 HC on GB10) | platform-neutral loader change; edits `nvidia/` HC only |
| [#72136](https://github.com/vllm-project/vllm/pull/72136) | HiSparse for AMD Qwen4Exp QSA | bdubs00 | open, merge conflict | 12-06 | host-backed QSA KV offload on the AMD QSA backend; shares metadata with NVIDIA | not stated |
| [#72130](https://github.com/vllm-project/vllm/pull/72130) | `get_packed_hybrid_block_size` for packed QSA+GDN caches | shangrilar | open | 12-06 | sizes the packed block row per GDN cycle; smaller blocks, finer prefix-cache grain | platform-neutral (amd/nvidia/xpu model files); tested by a third party on gfx1201 |
| [#68648](https://github.com/vllm-project/vllm/pull/68648) | HC-SP: MXFP4-quantized MoE all-gather | mjkvaak-amd | draft, conflict | 12-04 | under `--enable-hc-sp`, quantize tokens to MXFP4 before the gather | **no** (MI355X; MXFP4 path) |
| [#68235](https://github.com/vllm-project/vllm/pull/68235) | Fuse HC up projection and gate mix from 256 rows | eppaneamd | draft, conflict | 11-30 | one Triton kernel keeps the `[M,10240]` gate on chip | **no** (gfx950); reviewer notes only whole-site fusion wins at decode sizes |
| [#59575](https://github.com/vllm-project/vllm/issues/59575) | Qwen3.8-Flash-Next gfx950 / MI355X tracker | mjkvaak-amd | open | 12-03 | AMD's plan and best stack for `qwen4_exp` | **gfx950 tracker**; no gfx942 counterpart found |
| [#71967](https://github.com/vllm-project/vllm/pull/71967), [#71973](https://github.com/vllm-project/vllm/pull/71973), [#71992](https://github.com/vllm-project/vllm/pull/71992) | Qwen4 day-0 series 1/N–3/N | hongxiayang | merged 12-06 | 12-06 | MTP draft inherits `--quantization-config`; `--monokernel` for Qwen4-35B-A3B; no in-serving Triton JIT. Announced next parts: "QSA trims, stock-path fused HC, QSA through amd-kernels" | `--monokernel` refuses non-gfx950 (`specialized_decode/runtime.py`) |
| [#71659](https://github.com/vllm-project/vllm/pull/71659) | Add Qwen4 MoE | gau-nernst | merged 12-04 | 12-04 | `qwen4_moe` on Qwen4Exp; NVFP4 KV on SM90/SM100; AITER indexer scoring and fused GDN prefill on AMD | inherits `qwen4_exp/amd` |
| [#71737](https://github.com/vllm-project/vllm/pull/71737) | Recipe: Qwen4-35B-A3B | gau-nernst | merged 12-04 | 12-04 | AMD rows: `mi350x`, `mi355x` verified; AMD re-quantizes routed experts to MXFP4 | **no MI300X/MI325X entry** |
| [#62909](https://github.com/vllm-project/vllm/pull/62909) | Tune GDN Triton prefill kernels on gfx942 | phambinhfin | open | 12-03 | CDNA3 configs for `chunk_o`, `chunk_scaled_dot_kkt`, `wy_fast`, `chunk_delta_h` (NVIDIA lists use 68–72 KiB LDS, never launch) | yes |
| [#41446](https://github.com/vllm-project/vllm/pull/41446) | GDN FLA prefill kernels on MI300X | zobinHuang | open, conflict | 11-14 | fused `fwd_h+fwd_o` for small non-varlen batches | yes (Qwen3.5) |
| [#67270](https://github.com/vllm-project/vllm/pull/67270) | AITER tgemm for tuned shapes on gfx942 | frida-andersson | draft (waits for AITER pin) | 12-05 | Qwen4Exp low-latency GEMM hook is a no-op on gfx942 today; routes tuned shapes to `tgemm` | yes (MI325X) |
| [#69040](https://github.com/vllm-project/vllm/pull/69040) | 32-column BF16 intermediate pad for AITER on CDNA3 | frida-andersson | draft | 11-26 | skip zero tail columns in BF16 MoE (Flash-Next TP4) | yes |
| [#68150](https://github.com/vllm-project/vllm/pull/68150) | Re-quantize block-FP8 MoE experts to int4 on gfx942 | xaguilar-amd | merged 12-01 | 12-01 | `int4_per_group_32` online MoE on AITER FlyDSL a16wi4 (gfx942 has no MXFP4 MoE kernels) | yes |
| [#63280](https://github.com/vllm-project/vllm/pull/63280) | AITER W4A16 linear (`gemm_a16w4`) | TwelveNights | open | 12-07 | int4 weight-only linears on MI300 | yes |
| [#59442](https://github.com/vllm-project/vllm/pull/59442) | HC `combine_and_mix` on AITER FlyDSL two-stage | mjkvaak-amd | merged 11-20 | 11-20 | decode-width HC fusion | yes (gfx942 and gfx950) |
| [#65474](https://github.com/vllm-project/vllm/pull/65474), [#62589](https://github.com/vllm-project/vllm/pull/62589), [#62590](https://github.com/vllm-project/vllm/pull/62590) | QSA indexer/sparse GQA tuning | mjkvaak-amd, tc3oliver | merged | 11-17…11-24 | tiled indexer scoring, sparse GQA prefill profile | yes |
| [#69294](https://github.com/vllm-project/vllm/pull/69294) | Grouped QSA indexer scorer for MTP verify rows | maeehart | **closed** | 11-30 | — | was gfx942/gfx950; now unowned |
| [#71215](https://github.com/vllm-project/vllm/pull/71215) | GDN RecoverSSM on AMD Qwen4Exp | maeehart | open | 12-03 | lifts `supports_replayssm=False` on AMD | validated on gfx950 only |
| [#57497](https://github.com/vllm-project/vllm/pull/57497), [#60021](https://github.com/vllm-project/vllm/pull/60021), [#69479](https://github.com/vllm-project/vllm/pull/69479), [#64369](https://github.com/vllm-project/vllm/pull/64369) | PLE on ROCm: CPU offload, fused Triton, disk offload, per-token mode | mrodden, mjkvaak-amd, amd-satre | merged, merged, open, open | 10-09…12-05 | n-gram table placement and lookup | generic ROCm paths |
| [#61471](https://github.com/vllm-project/vllm/pull/61471), [#59478](https://github.com/vllm-project/vllm/pull/59478) | HC/MoE sequence parallelism on ROCm; FlyDSL INT4 QuickReduce | AndreasKaratzas, mjkvaak-amd | merged | 10-16… | TP collectives | not gfx-specific |
| [#68544](https://github.com/vllm-project/vllm/issues/68544) | MonoKernel tracking | dllehr-amd | open | 11-20 | per-model mono PR list; `qwen4_exp` entries are all MI355X | DSv4.1 has gfx942 mono ([#60731](https://github.com/vllm-project/vllm/pull/60731), merged) — precedent only |
| [#66485](https://github.com/vllm-project/vllm/pull/66485), [#66484](https://github.com/vllm-project/vllm/pull/66484), [#64662](https://github.com/vllm-project/vllm/pull/64662) | split-KV segments, MXFP4 MoE tiles, MI325X TP4 FP8 MoE config (Flash-Next) | tc3oliver | merged | 12-02…12-04 | this author's earlier gfx942 work | yes |

## ROCm/aiter

| PR | Title (short) | Author | State | Updated | What it changes | gfx942 |
|---|---|---|---|---|---|---|
| [#9326](https://github.com/ROCm/aiter/pull/9326) | gfx942 block-FP8 fMoE rows for Qwen3.5/3.6/4-35B-A3B | gwokhou | open, no review | 12-06 | 5 tuned 1-stage ASM rows, M=1024–16384, E=256/top-8/2048/512; M≤512 deliberately left on default heuristic | **yes** (MI300X, 304 CU) |
| [#8570](https://github.com/ROCm/aiter/pull/8570) | gfx942 QSA indexer, full and prepared APIs | apinge | open, bot "waiting on author" | 12-06 | prefill/decode indexer (Triton prep + FlyDSL logits/top-k), keeps SGLang state contract; +6060 lines | **yes** |
| [#6083](https://github.com/ROCm/aiter/pull/6083) | FlyDSL QSA indexer + sparse GQA, gfx942 schedule | SamiAario-AMD | open, stacked on #5996 | 12-01 | gfx942-only decode schedule changes | **yes** |
| [#5996](https://github.com/ROCm/aiter/pull/5996) | FlyDSL QSA indexer scorer + sparse GQA | SamiAario-AMD | open, long review, split requested | 12-01 | base FlyDSL QSA layer; vLLM hook is draft [vllm#59437](https://github.com/vllm-project/vllm/pull/59437); tracker says the Triton QSA was within 0.2% and FlyDSL QSA is not in the best stack | gfx950 primary, gfx942 via #6083 |
| [#8792](https://github.com/ROCm/aiter/pull/8792) | gfx942 fused GDN decode and MTP verify, fp32 state | yicyang | open, approved, CI green on MI300X | 12-04 | one FlyDSL launch per layer (conv update + gating + L2 norm + recurrence); opt-in, accepts only Qwen3.8 shapes | **yes**; no vLLM caller |
| [#8804](https://github.com/ROCm/aiter/pull/8804) | gfx942 GDN prefill front (conv + split + q/k L2 norm) | yicyang | open, approved | 12-05 | author claims 36–40% faster front at Qwen3.8 TP1/TP2; opt-in, Qwen3.8 TP1/TP2 shapes only | **yes**; no vLLM caller |
| [#8791](https://github.com/ROCm/aiter/pull/8791) | GDN `chunk_o` default tile for 80-CU parts | yicyang | open | 12-03 | MI308-class tile | 80-CU gfx942 only |
| [#9276](https://github.com/ROCm/aiter/pull/9276), [#9309](https://github.com/ROCm/aiter/pull/9309), [#9198](https://github.com/ROCm/aiter/pull/9198) | Qwen4-35B-A3B MXFP4 sort / block-FP8 / BF16 fMoE rows | hongxiayang, yichiche | open, open, merged | 12-04…12-05 | Qwen4 MoE tuning | **gfx950 only** |
| [#9251](https://github.com/ROCm/aiter/pull/9251), [#9204](https://github.com/ROCm/aiter/pull/9204) | gfx942 MoE on the FlyDSL whole-MoE backend (fp8 per_1x128, bf16) | coderfeli | open | 12-07 | moves cu_num=80 rows | 80-CU gfx942 |
| [#9287](https://github.com/ROCm/aiter/pull/9287), [#9289](https://github.com/ROCm/aiter/pull/9289) | gfx942 fMoE ASM hazards (s_nop, LDS barriers) | jgong5 | open | 12-05 | correctness fixes in the blockscale fMoE kernels #9326 selects | yes |
| [#8936](https://github.com/ROCm/aiter/pull/8936) | gfx942 end-to-end MXFP4 a16w4 MoE via FlyDSL | samremes | open | 12-04 | weight-only MXFP4 MoE on gfx942 | yes |
| [#7008](https://github.com/ROCm/aiter/pull/7008) | QSA FP8 KV and FP8/FP4 index caches | ZLkanyo009 | merged 11-09 | 11-09 | Triton QSA cache dtypes | not stated |
| [#9146](https://github.com/ROCm/aiter/pull/9146) | unified_attention: short verify queries on gfx942 | ajassani | open | 12-07 | dense attention verify blocks | yes (not QSA) |
| [#6693](https://github.com/ROCm/aiter/pull/6693) | Flash-Next FP8 fMoE configs for gfx942 (MI325X) | tc3oliver | merged 10-22 | 10-22 | Flash-Next shape, not Qwen4-35B-A3B | yes |

## sgl-project/sglang

| PR / issue | Title (short) | Author | State | Updated | What it changes | gfx942 |
|---|---|---|---|---|---|---|
| [#55533](https://github.com/sgl-project/sglang/pull/55533) | QSA/MTP: skip unused draft-extend rows, KV-only prefill draft, avoid PLE/FP4 syncs | vincentzed | open, active bot review | 12-07 | selected-row draft extend; measured on B300 | platform-neutral; not AMD-tested |
| [#55240](https://github.com/sgl-project/sglang/issues/55240) | AMD Qwen4 Day-0 | HaiShaw | open | 12-04 | links [#55190](https://github.com/sgl-project/sglang/pull/55190) split-K QSA decode/verify on HIP, [#55191](https://github.com/sgl-project/sglang/pull/55191) HC combine+norm on HIP, [#55192](https://github.com/sgl-project/sglang/pull/55192) M-RoPE, [#55193](https://github.com/sgl-project/sglang/pull/55193) packed GDN projections on gfx950 | HIP-generic, measured on MI355X |
| [#44304](https://github.com/sgl-project/sglang/issues/44304) | Flash-Next gfx950 / MI355X tracker | ChangLiu0709 | open | 11-06 | — | gfx950 |
| [#46945](https://github.com/sgl-project/sglang/pull/46945) / [#49765](https://github.com/sgl-project/sglang/pull/49765) | Fit QSA relative prefill indexer in gfx942 LDS / pause MI30x nightly | michaelzhang-ai | open / draft | 11-14 / 11-11 | QSA prefill indexer needed 80 KiB LDS; gfx942 has 64 KiB; MI30x Flash-Next nightly failing | **gfx942 bug, open** |

## ROCm/ATOM (SGLang/ATOM plugin stack)

Most gfx942 `qwen4_exp` work outside vLLM lands here, mainly by ZLkanyo009,
apinge, zovonoir and yicyang.

| PR | Title (short) | State | Updated | gfx942 relevance |
|---|---|---|---|---|
| [#4160](https://github.com/ROCm/ATOM/pull/4160) | Support Qwen4-35B-A3B (aliases onto `qwen4_exp`, HC row kernel at hidden 2048) | merged | 12-04 | tested on MI355X only |
| [#3426](https://github.com/ROCm/ATOM/pull/3426), [#3943](https://github.com/ROCm/ATOM/pull/3943) | FlyDSL GDN prefill under ReplaySSM (MTP) on gfx942; BV16 for small verify grids | merged | 11-19, 12-04 | yes |
| [#3521](https://github.com/ROCm/ATOM/pull/3521), [#4030](https://github.com/ROCm/ATOM/pull/4030) | Flash-Next TP2/TP4 MoE padding and BF16 MTP on gfx942; AITER greedy argmax on gfx942 | merged | 11-26, 12-04 | yes |
| [#3994](https://github.com/ROCm/ATOM/pull/3994) | measured HC row limits on gfx942 | **closed**: kernel gain (+18.8% at M3) gave no stable model-level benefit | 12-04 | 80-CU gfx942 |
| [#2771](https://github.com/ROCm/ATOM/pull/2771) | PLE n-gram table in pinned host memory over UVA | merged | 11-10 | generic |
| [#3643](https://github.com/ROCm/ATOM/pull/3643) | CI: MI308 Flash-Next cases | open | 11-27 | 80-CU gfx942 |

ROCm/vllm: no Qwen4-specific PRs found in the search.

### Searches run

`gh search prs|issues` over vllm-project/vllm, ROCm/aiter, sgl-project/sglang,
ROCm/ATOM, ROCm/vllm for: `qwen4`, `Qwen4Exp`, `qwen4_exp`, `Qwen4-35B-A3B`,
`Qwen3.8`, `QSA`, `gfx942`, `MI300X`, `MI325X`, `MI308`, `GDN gfx942`,
`gated delta gfx942`, `hyper-connection`, `PLE`, `MTP ROCm`,
`block-FP8 MoE gfx942`, `monokernel gfx942`, roadmap terms; plus author
`tc3oliver`. Search returns at most 100 hits per query, so a PR whose title
uses none of these words can be missing.

## Direction status (gfx942)

| Direction | Status on gfx942 | Who | Evidence |
|---|---|---|---|
| QSA indexer / top-k / sparse attention | **in progress**, well covered | mjkvaak-amd (vLLM Triton), apinge, SamiAario-AMD (AITER FlyDSL) | vllm#70211, #69266, merged #65474/#62589/#62590; aiter#8570, #6083 |
| QSA indexer for MTP verify rows | **open gap** (grouped scorer PR closed) | — | vllm#69294 closed |
| GDN prefill | **partial**: Triton tuning in review; vLLM's fused single-kernel prefill and FlyDSL conv prefill gated to CDNA4 (`get_cdna_version() != 4` in `qwen_gdn_linear_attn.py`); AITER gfx942 front exists with no vLLM caller | phambinhfin (vLLM Triton), yicyang (AITER, SGLang side) | vllm#62909, #41446; aiter#8804; vllm#72099 (gfx950) |
| GDN decode / MTP verify | **kernel exists, not wired**: AITER gfx942 fused decode+verify, opt-in, Qwen3.8 shapes only | yicyang | aiter#8792 |
| HC / gated residual | **partial**: decode-width combine_and_mix done; mid-row fusions gfx950-only; one gfx942 attempt closed for no model-level gain | mjkvaak-amd, eppaneamd | vllm#59442 (merged), #68235; ATOM#3994 |
| Fused MoE / expert GEMM | **in progress**: Qwen4 shape block-FP8 prefill rows (M≥1024); decode M≤512 and BF16 rows for Qwen4 shape on gfx942 absent | gwokhou | aiter#9326; gfx950 rows #9198/#9309/#9276 |
| FP8 / INT4 / MXFP4 | FP8 KV for QSA **in progress** (#69266); online int4 MoE **done** (#68150); MXFP4 a16w4 MoE **in progress** (aiter#8936); recipe's MXFP4 W4A4 MoE is **gfx950-only** (no FP4 MFMA on gfx942); NVFP4 KV is NVIDIA-only | xaguilar-amd, samremes | vllm#68150, aiter#8936, aiter#8379 |
| Fusion / persistent / HIP graph | `--monokernel` **gfx950-only** (runtime check; 158 KB LDS arena vs 64 KB on gfx942); tgemm hook no-op on gfx942 until #67270 | hongxiayang, samremes; frida-andersson | vllm#71973, #65188, #67270 |
| PLE embedding | **done** at the ROCm level (CPU offload, fused Triton); disk offload and per-token mode open | mrodden, mjkvaak-amd, amd-satre | vllm#57497, #60021, #69479, #64369 |
| MTP / spec decode | runs (recipe uses MTP-3 on AMD); RecoverSSM validated on gfx950 only; gfx942 verify-path kernels exist in AITER/ATOM, not in vLLM | maeehart, yicyang | vllm#71967, #71215; aiter#8792 |
| KV / recurrent / prefix cache | packed block size **in progress** (platform-neutral); fused GDN prefill + prefix checkpoints gfx950-only; HiSparse AMD in progress | shangrilar, hongxiayang, bdubs00 | vllm#72130, #72099, #72136, RFC #71747 |
| Scheduler | nothing ROCm- or Qwen4-specific found | — | — |
| TP / EP / RCCL | INT4 QuickReduce and HC-SP **done**; MXFP4 gather and xGMI relay gfx950/TP2 drafts. **Inferred:** Qwen4-35B-A3B FP8 (39.7 GB + 20.5 GB n-gram table per the recipe) fits one 192 GB MI300X, so TP1 is the natural gfx942 baseline and TP/EP is low priority | mjkvaak-amd | vllm#59478, #61471, #68648 |

## Candidate contribution gaps on gfx942 (ranked)

Ranking weighs: nobody owns it, it is on the Qwen4-35B-A3B path, and this
repository can produce matched-pair evidence for it. None is a claim of
speedup; each needs a baseline first.

1. **gfx942 baseline and recipe entry for Qwen4-35B-A3B.** The recipe lists
   only `mi350x`/`mi355x`, and its AMD commands use MXFP4 MoE, which gfx942
   cannot run natively. Nobody has posted what actually dispatches on gfx942
   (GDN backend, MoE kernel, QSA path, MTP). A pinned smoke test, effective
   precision, fallback inventory and GSM8K is the P0 of this thread and the
   precondition for every row below. The precedent is the Flash-Next MI325X
   recipe entry by frida-andersson
   ([vllm#66911](https://github.com/vllm-project/vllm/pull/66911)), so the
   same person may do this next; check before starting.
2. **Wire AITER's gfx942 GDN kernels into vLLM for Qwen4 shapes.** aiter#8792
   (fused decode + MTP verify) and aiter#8804 (prefill front) are approved,
   gfx942-only and opt-in, but they accept only Qwen3.8 shapes and nothing in
   vLLM calls them; vLLM's own fused prefill is CDNA4-gated. The work is a
   shape gate for Qwen4's GDN heads plus a vLLM dispatch, after the profile
   shows that GDN matters. Check with yicyang first.
3. **MoE decode rows (M≤512) and BF16 rows for the Qwen4 shape on gfx942.**
   aiter#9326 covers block-FP8 prefill only and states that the default is
   adequate at low concurrency on its measurement. gfx942 has no BF16 Qwen4-shape
   rows (gfx950 has #9198). This continues this author's aiter#6693 /
   vllm#64662, so the tooling already exists. Do not redo #9326's prefill rows.
4. **QSA indexer for MTP verify rows.** The grouped verify scorer
   (vllm#69294) was closed and nothing replaced it; #70211 measured MTP-3
   decode as an indexer case. This ties directly to the EXP-002 question of
   when MTP pays for verification.
5. **gfx942 precision path study: FP8 vs online int4 vs MXFP4 a16w4 MoE.**
   Each piece exists (#68150 merged, aiter#8936 open, FP8 native), but no one has
   compared them on Qwen4-35B-A3B at matched quality. This is measurement
   work, a natural fit for this repository; an upstream PR follows only if a
   default turns out to be wrong.
6. **Prefix caching with GDN checkpoints on gfx942.** #72099 fixes the
   fallback for gfx950 only, because the fused prefill exists only there. On
   gfx942 the checkpointed Triton/FLA path is the only path. Cost is
   **Not established**; measure cold-vs-warm TTFT first (extends EXP-001/003).
7. **A gfx942 `qwen4_exp` tracker issue.** The gfx950 tracker (#59575) and the
   Kimi-K3 gfx942 tracker ([#52803](https://github.com/vllm-project/vllm/issues/52803))
   both exist; no gfx942 one does for this model. Opening one is cheap
   coordination, but it is an outward-facing action for the lead to decide.

Lower priority: a gfx942 `--monokernel` port (large, 64 KB LDS versus the 158 KB
arena, and likely AMD-owned, given the DSv4.1 gfx942 precedent); HC mid-row
fusion (ATOM#3994 found no model-level gain on gfx942; the #68235 review says
only whole-site fusion wins at decode sizes); PLE (covered).

## Work that would duplicate open PRs

- QSA indexer tuning and FP8 sparse attention on gfx942: vllm#70211, #69266
  (mjkvaak-amd); AITER gfx942 QSA indexer aiter#8570 (apinge).
- Qwen4-shape block-FP8 fMoE prefill rows on gfx942: aiter#9326 (gwokhou).
- GDN Triton prefill configs on gfx942: vllm#62909 (phambinhfin).
- tgemm on gfx942 for the Qwen4Exp hook: vllm#67270 (frida-andersson).
- hongxiayang's announced day-0 parts: "QSA trims, stock-path fused HC, QSA
  through amd-kernels". Their target is gfx950, but they edit the same files.
