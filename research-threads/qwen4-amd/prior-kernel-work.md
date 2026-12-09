# Prior AMD kernel work and what carries over to Qwen4 on gfx942

**Checked 2026-12-07, desk only (no GPU).** Sources:

- the public repos `tc3oliver/deepseek-v4-flash-mi300x` (`5b1ac71`, 2026-08-14) and
  `tc3oliver/qwen3.8-flash-next-mi325x` (`3bd4b49`, 2026-11-17);
- the branches of the forks `tc3oliver/vllm` and `tc3oliver/aiter`;
- every vLLM and AITER pull request authored by `tc3oliver`;
- vLLM `origin/main` `2e609948d8` and AITER `origin/main` `ea758a4cb`.

Every row is **Observed** (read from a diff, a tree or a PR page) unless it says otherwise. The
"Qwen4 op" column is a mapping, not a measurement.

**ROCmTune: not found.** I searched both repos above, the two fork branch lists, every
`tc3oliver` repository name, and GitHub code, commit and issue search (`ROCmTune`, `rocmtune`,
`rocm-tune`). None of them has it. If it lives in a private or unpushed location, I need a
pointer to it.

## Upstreamed pull requests

| method (PR) | upstreamed? | still on `main`? superseded? | reusable as-is for Qwen4? | Qwen4 op / shape it extends to | runtime change since |
|---|---|---|---|---|---|
| Tiled QSA indexer scoring, invisible columns skipped, a one-row decode kernel for ≤32 rows on CDNA3 ([vllm#62589](https://github.com/vllm-project/vllm/pull/62589)) | merged 2026-11-20 | yes. [vllm#65474](https://github.com/vllm-project/vllm/pull/65474) (mjkvaak-amd) generalized the row kernel into `_ROWS_KERNEL_PROFILES = {3: (32, 32, 4), 4: (128, 128, 2)}` and bounded the columns to `max_seq_len` | **already active**: it is the Triton scorer Qwen4 runs on gfx942, and it is why F11's AITER scorer loses at batch ≤32 | indexer: 4 heads x d128, ratio 4, 512 blocks; decode rows ≤32 | AITER's `qsa_paged_mqa_logits` exists and is gated off for FNUZ (F11). [vllm#70211](https://github.com/vllm-project/vllm/pull/70211) (open) retunes the same scorer |
| Sparse-GQA launch profile for gfx942/gfx950 ([vllm#62590](https://github.com/vllm-project/vllm/pull/62590)) | merged 2026-11-17 | partly. #65474 replaced the BF16 branch (head group padded to 16, one BF16 profile for both archs). The FP8-K/V one-warp branch remains | already active (BF16 KV) | `qsa_sparse_paged_attention`, 16 Q / 2 KV heads, d256 | AITER's FlyDSL `qsa_sparse_prefill` beats it on prefill by 1.03-2.7x with a gather (F12) |
| MI325X TP4 FP8 Triton fused-MoE config, E=512 N=160 ([vllm#64662](https://github.com/vllm-project/vllm/pull/64662)) | merged 2026-12-02 | yes | no: wrong E/N and device | method → `E=256,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json` (Qwen4 TP1). It does not exist on `main`; only `N=256` (TP2) exists for MI300X, and `N=512` exists for MI325_OAM | the Triton MoE path needs the gfx942 native extensions on this image (F1) |
| MXFP4 MoE tiles on gfx942, decode ≤512 rows vs batch ([vllm#66484](https://github.com/vllm-project/vllm/pull/66484)) | merged 2026-12-04 | yes (`_constrain_gfx942_tiles`) | n/a: Qwen4-FP8 has no MXFP4 experts | only an MXFP4 Qwen4 checkpoint would use it | the DSV4 repo's narrower OGS flags (256 experts, top-6) are subsumed for gpt-oss shapes |
| 64 split-KV segments for small decode batches on gfx942 ([vllm#66485](https://github.com/vllm-project/vllm/pull/66485)) | merged 2026-12-04 | yes (`max_seqs_64_segments`, CDNA3) | n/a: Qwen4 attention is QSA, not `triton_attn` | none directly. The same "fill 304 CUs" rule could apply to QSA decode splits | — |
| Larger prefill Q tile for Triton unified attention on sm80/sm89 ([vllm#63746](https://github.com/vllm-project/vllm/pull/63746)) | open | — | no (NVIDIA) | — | — |
| FMoE tuner: fall back to all sources when FlyDSL v2 cannot tune a shape ([aiter#6692](https://github.com/ROCm/aiter/pull/6692)) | merged 2026-11-03 | yes (`v2_tasks` logic). #9024 later fixed other candidate generators | yes, as a tool | tuning Qwen4's FP8 block-scale fMoE (E256, I512, top-8, model dim 2048) | the tuner gained per-candidate faults and auto-select (#5846) and graph-replay power sampling (#7480) |
| Qwen3.8-Flash-Next FP8 fMoE tuned rows, gfx942 304 CUs ([aiter#6693](https://github.com/ROCm/aiter/pull/6693)) | merged 2026-10-22 | yes | no: E512/top-10/I640 | method → `a8w8_blockscale_tuned_fmoe_qwen4_35b_a3b_gfx942.csv`. AITER `main` has Qwen4 rows only for gfx950 BF16 (#9198, 257 experts with the shared expert) | gfx942 a8w4 FlyDSL stage-1 kernel (#6247); FP8 stage-2 row table (#8669) |

## DeepSeek-V4-Flash on MI300X (repo overlays, not PRs by `tc3oliver`)

| topic | method in the repo | upstream state now | reusable for Qwen4? | Qwen4 op it extends to |
|---|---|---|---|---|
| GEMM autotuning | TP2 A8W8 block-scale GEMM tuned from runtime "not found tuned config" logs; `merge_tuned.py` merges by (gfx, CU, M, N, K) and rejects `errRatio != 0` | not upstreamed (repo tables) | **the method, yes**: log the misses, tune them, merge them safely | Qwen4's FP8 linears are the routed experts only (fMoE); the dense trunk is BF16, so the BF16 GEMM tables (hipBLASLt/AITER BF16) take this role |
| FP8 FNUZ | indexer-cache writer emits FNUZ bytes plus the shuffle on gfx942 (`fused_compress_quant_cache` `IS_FNUZ`) | not on `main` (no `IS_FNUZ` in `deepseek_v4/`) | lesson only | Qwen4's FP8 indexer already writes `current_platform.fp8_dtype()`; the open FNUZ gap is the AITER scorer gate (F11) |
| MXFP4 | fused-SiLU Triton grouped MoE; gfx942 OGS tile flags for 256 experts, top-6 | tiles upstreamed in general form (#66484); the fused-SiLU overlay was not, and it broke on Triton 3.7.1 | no (FP8 checkpoint) | — |
| MoE routing | pack-128 mask bound fix; top-k-6 fast routing; `activation=activation` forwarding | forwarding is on `main`; the mask fix is not (`offs_local < BLOCK_SIZE` absent) | no (the Triton MXFP4 path is unused here) | — |
| Sparse attention | AITER `pa_mqa_logits` int64 addressing at block size 256 under TP2; `rocm_aiter_mla_sparse` prefill at bh64 | not checked in AITER `main`; DSV4-only paths | **lesson, yes**: large-cache int64 offsets (Qwen4's Triton kernels already cast `physical_page` to int64) | QSA paged kernels |
| DSpark | causal multi-token verify for gqa<16; independent draft Gumbel noise | causal verify is on `main` (`rocm_aiter_mla.py`); the Gumbel salt is not | no (MLA-specific); Qwen4 uses MTP | — |
| TP2/TP4 | pure TP2, no EP, to keep 256-expert fast paths; TP2 tuning tables; MI325X TP4 MoE config (#64662) | — | the method, yes | Qwen4 TP2 shapes (N=256 MoE; the MI300X config exists on `main`) |
| Other | CPU KV-offload load WAR fence ([vllm#47291](https://github.com/vllm-project/vllm/pull/47291), closed); terminated-grammar guards ([vllm#42853](https://github.com/vllm-project/vllm/pull/42853), closed) | not merged | not kernel work | — |

From the Qwen3.8 repo: its overlay (tiled indexer, sparse-GQA `BLOCK_N=32`) became #62589 and
#62590. Its tuned AITER tables became aiter#6693.

## Carry-over actions for Qwen4 on gfx942, ranked

1. **Ship the F12 AITER sparse-prefill route**: task #18, already measured at 1.10-1.15x TTFT.
   It extends #62590's line of work. #62590's Triton profile, as replaced by #65474, is the
   baseline it must beat.
2. **gfx942 FP8 block-scale fMoE rows for Qwen4**: the #6693 method, run with the #6692 tuner, at
   E256 / I512 / top-8 (top-9 with the shared expert, as #9198 counts it). AITER `main` has
   Qwen4 rows for gfx950 BF16 only. Coordinate with `fmoe-tune.md`, which owns the MoE A/B.
3. **Triton FP8 MoE config `E=256,N=512` for MI300X** (Qwen4 TP1): the #64662 method. It is missing
   on `main`, and it matters only while the Triton MoE backend is the default (AITER off).
4. **Re-tune the indexer row kernel threshold for Qwen4's shapes.** #62589's ≤32-row switch and
   #65474's CDNA3 profile were measured on Flash-Next's 168-page table, while Qwen4 has
   1088-token pages. F11 shows the row kernel winning, so the gain is unknown. **Inferred**.
5. **Apply the miss-log, tune and merge loop to the BF16 trunk GEMMs**: the DSV4 method. Qwen4's
   dense layers are BF16, so this works only if `not found tuned config` events appear in
   Qwen4's serving log, which nobody has checked yet. **Not established**.
6. **Close F11 with a threshold, or leave it alone**: AITER's scorer wins only at 32 rows x 128K.
   Low value.
