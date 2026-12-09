# Feasibility: gaps #2 (gfx942 GDN kernels into vLLM) and #3 (gfx942 fMoE rows)

**Checked 2026-12-07.** Read-only: no GPU was used and nothing was built.
Sources: vLLM `origin/main` at `978ffa43ba`, AITER `origin/main` at `080a5777e`,
the diffs of [aiter#8792](https://github.com/ROCm/aiter/pull/8792) (head
`3d00185e`) and [aiter#8804](https://github.com/ROCm/aiter/pull/8804) (head
`9c668eb3`), and the two checkpoints' `config.json`. Line numbers refer to those
commits and will drift. Every statement here is **Observed** (read from code,
a config or a PR page) unless it carries another label. No performance number
in this file was measured here. Gap numbers follow
[`upstream-survey.md`](upstream-survey.md).

## Shapes that matter

From each checkpoint's `config.json` (`text_config`):

| | Qwen4-35B-A3B-FP8 | Qwen3.8-Flash-Next-FP8 |
|---|---|---|
| layers: linear (GDN) / full (QSA) | 30 / 10 | 36 / 12 |
| `hidden_size` | 2048 | 2560 |
| GDN `linear_num_key_heads` / `linear_num_value_heads` | **16 / 32** (ratio 2) | 16 / 48 (ratio 3) |
| GDN key / value head dim | 128 / 128 | 128 / 128 |
| `linear_conv_kernel_dim` | 4 | 4 |
| `mamba_ssm_dtype` | float32 | float32 |
| `num_experts` / `num_experts_per_tok` | **256 / 8** | 512 / 10 |
| `moe_intermediate_size` / `shared_expert_intermediate_size` | **512 / 512** | 640 / 640 |
| FP8 scheme | block `[128,128]`, dynamic activations | same |

Per-rank GDN head pairs `(k, v)` for Qwen4: TP1 `(16, 32)`, TP2 `(8, 16)`,
TP4 `(4, 8)`. For Flash-Next: `(16, 48)`, `(8, 24)`, `(4, 12)`.

---

## Gap #2: AITER gfx942 GDN kernels for Qwen4 in vLLM

### What the two AITER PRs accept

| | aiter#8792 fused decode + chain MTP verify | aiter#8804 prefill front |
|---|---|---|
| State | open, approved (xytpai), heavy CI green on an MI300X shard | open, approved (xytpai), heavy CI green on an MI300X shard |
| Entry points | `fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl`, `..._verify_flydsl`, probe `gdn_fused_decode_supported` (`aiter/ops/flydsl/gdn_decode.py`, new) | `flydsl_gdn_prefill_front`, probe `gdn_prefill_front_supported` (`aiter/ops/flydsl/gdn_prefill.py`, new) |
| Arch | `get_gfx_runtime() == "gfx942"` only | gfx942 only |
| Head whitelist | `_QWEN38_HEADS = ((16, 48), (8, 24), (4, 12))` | `_QWEN38_HEADS = ((16, 48), (8, 24))` |
| Other requirements | K = V = 128, `scale == K**-0.5`; flat `[q|k|v|z]` in_proj (`qkvz_layout="flat"`; interleaved Qwen3-Next is rejected); BF16 projections and conv state/weights; conv width 4 (state `[slots, C, 3]`); FP32 SSM pool `[slots, HV, 128, 128]` with contiguous heads; `A_log` FP32; alignment checks; verify takes ≤ 8 draft tokens and chain only (topk 1) | same layout family; outputs L2-normalised q, k `[1,T,H,128]` and v `[1,T,HV,128]`; the caller computes g/beta; `metadata` (block 128) avoids one host copy per call |
| Author's own caveat | "304-CU gfx942 (MI300X, MI325X): correctness is arch-generic, but performance is not measured there." | same, plus "neither tests nor timings ran there"; batches of hundreds of 1-token sequences are ~7% slower |
| Baseline in the claim | SGLang's two launches (FlyDSL conv update + `flydsl_gdr_decode`/`flydsl_gdr_mtp_sglang`) | causal-conv split launch + two `l2norm` launches |

**How general the kernels are.** The kernels themselves are written in terms
of `H`, `HV` and `RATIO = HV // H`, with `assert HV % H == 0 and D == 128`. The
kernel name is specialised per `(H, HV)`, and the q/k-sharing logic
(last-reader conv-state write-back) loops over `RATIO`. No constant `3` or `48`
appears in the kernel bodies; the Qwen3.8 restriction lives only in the
whitelist tuple and in the tests' parametrisation. **Inferred:** Qwen4's
`(16, 32)`/`(8, 16)`/`(4, 8)` are inside what the kernels compute, and the AITER
change is a whitelist extension plus tests. **Not established:** whether they
are correct at ratio 2 (no test ran it) or faster than vLLM's current path
(see below).

### What vLLM runs on gfx942 today (no change)

All references are to
`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`, unless marked
`_aiter_ops.py`. Qwen4Exp's AMD model builds `QwenGatedDeltaNetAttention` with
`gqa_interleaved_layout=False`, so the layout is flat
(`vllm/models/qwen4_exp/amd/model.py:224-228`).

- **Decode, non-spec.** `forward_hip` (`:1523`) calls `_forward_core_rocm`
  (`:2096`), which dispatches decode-only batches (`:2138-2155`) to
  `_forward_core_decode_aiter` (`:2872`): two AITER **Triton** launches,
  `fused_reshape_causal_conv1d_update_single_token` and then
  `fused_rearrange_sigmoid_gated_delta_rule`. vLLM's own fused single-launch
  decode, `_forward_core_decode_aiter_fused` (`:2939`, AITER Gluon
  `fused_gdn_decode_qkvz`), is gated by `is_fused_gdn_decode_enabled`
  (`_aiter_ops.py:3034`: `on_gfx950()` only). Its shape check,
  `_aiter_fused_gdn_decode_unsupported_reason` (`:1112-1141`), already allows
  ratio 2 or 3, BF16 conv state, FP32 SSM state, no speculative decoding and an
  unquantized `out_proj`.
- **Decode with MTP.** `VLLM_GDN_DECODE_KERNEL` defaults to `"cuda"`, so with a
  speculative config `enable_fused_gdn_spec_decode` is set (`:1052-1073`), and
  the spec path goes through `fused_mtp_decode_impl()`, which on ROCm is
  `fused_gdn_decode_post_conv_mtp_triton` (`:263-273`, used at `:3137-3160`).
  vLLM writes per-step states into `spec_state_indices_tensor` slots and uses
  `num_accepted_tokens`.
- **Prefill front.** With FlyDSL conv gated to CDNA4 (`_flydsl_causal_conv1d_prefill`,
  `:198-213`), gfx942 runs Triton `causal_conv1d_fn` (`:2331-2365`), then
  `fused_post_conv_prep(..., apply_l2norm=True)` (`:2459-2471`), a single
  launch that does the q/k L2 norm and the g/beta gating together. The fused
  single-kernel prefill (`:2417-2458`) is CDNA4-only, through
  `_aiter_gdn_fused_prefill`.
- **Padding.** vLLM pads graph rows with `NULL_BLOCK_ID` (block 0) in
  `non_spec_state_indices_tensor` (`vllm/v1/attention/backends/gdn_attn.py:816`,
  `:934`); aiter#8792 treats `-1` as padding.

**Inferred:** both AITER PRs measured themselves against SGLang's launch
sequence, not vLLM's. vLLM's decode is already two launches and its prefill
front already fuses the L2 norm into the gating kernel. The headline savings
(36-40% on the front, measured on an 80-CU part) therefore cannot be carried
over to vLLM on a 304-CU MI300X. A kernel A/B against vLLM's own two
launches is the first thing to measure.

### What a shape gate plus a vLLM dispatch would need

**AITER (one small PR, or a review suggestion on #8792/#8804 before they
merge):**

1. `aiter/ops/flydsl/gdn_decode.py`: extend the whitelist with
   `(16, 32), (8, 16), (4, 8)`, and rename it so it no longer says Qwen3.8 only.
   The probe and `_check_heads` read the same tuple.
2. `aiter/ops/flydsl/gdn_prefill.py`: extend `(16, 32), (8, 16)`.
3. `op_tests/test_flydsl_linear_attention.py` and
   `op_tests/test_causal_conv1d_prefill_split_qkv.py`: add the Qwen4 pairs to
   the existing `@pytest.mark.parametrize("num_k_heads,num_v_heads", ...)` and to
   the `main()` loop that CI actually runs (a Copilot review on #8804 notes
   that CI runs the file as `python3 <file>`). The existing reference
   comparisons (atol 0 on conv-state shift, 1e-4 on states, `rtol=2e-2,
   atol=1e-4` on output) carry over.
4. Best done after #8792 and #8804 merge, or as a follow-up on them, so the
   author's open review is not split.

**vLLM (one PR, after an AITER release containing the above is pinned;
`docker/Dockerfile.rocm_base:12` pins `v0.1.30.post2` today):**

1. `vllm/_aiter_ops.py`: next to `is_fused_gdn_decode_enabled` (`:3034`), add
   `is_flydsl_gdn_decode_gfx942_available()`: CDNA3 check, import check for
   `aiter.ops.flydsl.gdn_decode`, and `VLLM_ROCM_USE_AITER` as the master switch,
   following `is_gdn_flydsl_prefill_available` (`:3206`).
2. `qwen_gdn_linear_attn.py`:
   - near `:119-140`, an optional import guarded like `GDN_AITER_FUSED_DECODE_AVAILABLE`;
   - in `__init__` (near `:989-997`), a `use_flydsl_gdn_decode_gfx942` flag
     with a `_..._unsupported_reason` modelled on `:1112-1141`, adding
     `conv1d.bias is None` (the FlyDSL op takes no conv bias), the per-rank head
     pair, FP32 SSM dtype and no ReplaySSM;
   - in `_forward_core_rocm` (`:2138-2155`), a third branch for decode-only
     batches that calls the probe once and then
     `fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(qkvz, ba, conv_state,
     conv_weights, A_log, dt_bias, scale, ssm_state, out, ssm_state_indices,
     num_k_heads, z_out=z_out, qkvz_layout="flat")`. The op indexes the conv and
     SSM pools with the same index, as vLLM does
     (`non_spec_state_indices_tensor`). The gated RMSNorm stays where it is,
     because the FlyDSL op emits z, not the normed output;
   - the padding contract: map `NULL_BLOCK_ID` rows to `-1`, or confirm that
     writes into block 0 are harmless. **Not established**; check with the
     reviewer;
   - prefill front (optional second step): at `:2331-2365` and `:2459-2471`,
     replace `causal_conv1d_fn` + `fused_post_conv_prep` with
     `flydsl_gdn_prefill_front` + `fused_post_conv_gating` (already used in
     the CDNA4 branch at `:2430-2436`). Gate it off while
     `attn_metadata.checkpoint is not None`, until prefix-cache checkpoints are
     shown to be written correctly.
3. MTP verify: **defer.** aiter#8792's verify follows SGLang's rollback
   contract (`intermediate_states [row, step, HV, V, K]`,
   `intermediate_conv_window`, SSM state read-only). vLLM's spec path writes
   per-step states into `spec_state_indices_tensor` slots with
   `num_accepted_tokens`. Adapting it means changing a contract, not adding a dispatch.

**Tests.**

- AITER: the op tests above, on MI300X (304 CU), at the three Qwen4 pairs,
  including pad rows and the conv-state write-back.
- vLLM kernel level: extend `tests/kernels/mamba/test_gdn_rocm_layout_dispatch.py`
  (dispatch selection) and add a decode-equivalence test next to
  `tests/kernels/mamba/test_gdn_forward_core_split.py`: same inputs through
  `_forward_core_decode_aiter` and the FlyDSL branch; compare output, z, conv
  state and SSM state, with NULL-block rows present. Note that
  `tests/kernels/mamba/test_replayssm_*` are not on this path.
- Model level: GSM8K (the harness in `tests/evals/qwen4_exp/` has a ROCm
  config only for Flash-Next-FP8; Qwen4 needs a new YAML) with the dispatch on
  and off, in the same session (matched pair), plus a NIAH spot check at 64K.
- Performance: a kernel A/B against vLLM's two Triton launches at the Qwen4
  TP1 pair for batch 1-256 on MI300X, then serving TPOT at TP1. **Inferred:** the
  decode grid is `B × HV` workgroups, so at batch 1 Qwen4 TP1 launches 32
  workgroups on 304 CUs. Low-batch decode is latency-bound either way; the
  payoff, if any, is launch count and HBM round trips, and must be measured.

### Has anyone signalled the vLLM side?

**No signal found.**
- yicyang's GDN kernels are consumed by SGLang: an `apinge/sglang` fork PR
  #111, "[AMD][Qwen3.8] Route GDN decode, MTP verify and prefill front end
  through aiter FlyDSL kernels on gfx942" (merged in the fork), and the ATOM
  plugin. No yicyang PR in vllm-project/vllm was found.
- `gh search` for `gdn_fused_decode_supported` and `gdn_prefill_front` finds
  only the two AITER PRs.
- AMD's vLLM Qwen4 day-0 series (hongxiayang, 1/N–4/N) targets gfx950; its
  announced remaining parts do not include GDN on gfx942.
- [vllm#62909](https://github.com/vllm-project/vllm/pull/62909) (phambinhfin,
  open) tunes the Triton GDN **prefill** kernels on gfx942. It does not touch
  decode, but a prefill-front change would sit downstream of it; coordinate.

**Recommendation.** Ask on aiter#8792 whether the author minds Qwen4 head
pairs being added, then do the vLLM decode dispatch only. Treat the prefill
front and MTP verify as later, separate questions. Before any of it, the gap-#1
baseline profile must show that GDN decode is a material share of the step
time on gfx942. **Not established** today.

---

## Gap #3: gfx942 fMoE rows for E=256 / top-8 / I=512

### File format and lookup

- **Tuned tables.** `aiter/configs/tuned_fmoe.csv` plus every
  `aiter/configs/model_configs/*tuned_fmoe*.csv` (not `untuned`) are merged at
  runtime into a temporary `tuned_fmoe.csv` unless the `AITER_CONFIG_FMOE` env
  var names a file (`aiter/jit/core.py:326-335`, `:410-414`, `:880-905`).
- **Header** (e.g. `a8w8_blockscale_tuned_fmoe_qwen3_5_35b.csv`):
  `gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1,block_m,ksplit,us1,kernelName1,err1,us2,kernelName2,err2,us,run_1stage,xbf16,flat,tflops,bw,nt`
  (some files carry `_tag` instead of `nt`).
- **Lookup key** (`aiter/fused_moe.py:2967-3036`, `get_2stage_cfgs`):
  `(gfx, cu_num, token, model_dim, inter_dim, expert, topk, act_type, dtype,
  q_dtype_a, q_dtype_w, q_type, use_g1u1, doweight_stage1)`. Here `gfx` comes
  from `get_gfx_runtime()` and `cu_num` from `get_cu_num()`, so an MI300X row is
  `gfx942,304` and an MI308X row is `gfx942,80`; they do not share rows.
- **Token tier.** `token` is the padded M: `nextPow2(M)` below 32768, then the
  32768/131072 tiers (`aiter/moev2/shapes.py:47-61`). Decode rows are therefore
  `1,2,4,…,512`. A missing row falls back to a smaller tier only above 32768
  (`fused_moe.py:3076-3100`); otherwise the default heuristic applies.
- **Untuned input** (`*_untuned_fmoe*.csv`):
  `token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1`.
- **Tuner:** `csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py` (README in
  the same directory). `-i <untuned> -o <tuned> [-o2 <profile>] [--last] [--all]
  [--errRatio] [--mp]`. It searches CK 2-stage, ASM 1-stage and FlyDSL
  candidates (it imports the FlyDSL a16w16 and a8w4 gfx942 kernel lists) and
  keeps the fastest under `--errRatio`. Existing shapes in `-o` are skipped
  unless `--all` is given; `-i` and `-o` must differ.

### Which key vLLM will look up for Qwen4

- **Shared-expert fusion changes the key.** With
  `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`, the shared expert is folded in
  and the key is `expert=257, topk=9`; that is what AITER's gfx950 BF16 rows use
  ([aiter#9198](https://github.com/ROCm/aiter/pull/9198)). The env default is
  `False` (`vllm/envs.py:1504-1507`), which gives `expert=256, topk=8`; that is
  what [aiter#9326](https://github.com/ROCm/aiter/pull/9326) tuned. The AMD
  tracker's best stack sets it to `1`. Rows are needed for whichever setting
  the baseline uses, and possibly both.
- **inter_dim is per rank:** TP1 512, TP2 256, TP4 128.
- **FP8 on gfx942:** `q_dtype_a = q_dtype_w = torch.float8_e4m3fnuz`,
  `q_type = QuantType.per_1x128`, `dtype = torch.bfloat16`.
- **Not established:** which MoE backend vLLM's oracle actually selects for
  this checkpoint on gfx942 (AITER fused_moe, or Triton `fused_moe` with JSON
  configs). Read the startup log during the gap-#1 baseline before tuning
  anything.

### What exists today for this shape (AITER origin/main, every tuned CSV scanned)

Rows with `model_dim=2048`, `expert ∈ {256, 257}`, `inter_dim ∈ {512, 256, 128}`:

| File | gfx, CU | E / topk | I | dtype | tokens |
|---|---|---|---|---|---|
| `a8w8_blockscale_tuned_fmoe_qwen3_5_35b.csv` | gfx950, 256 | 256 / 8 | 512 | block FP8 | 64, 128, 256 |
| `qwen3_5_35b_fp8_ptpc_tuned_fmoe.csv` | **gfx942, 80** (MI308X) | 257 / 9 | 512 and 128 | per-token FP8 (not block) | 1 … 32768 (and up to 131072 at I=128) |
| `qwen3_6_35b_a3b_bf16_tuned_fmoe.csv` | gfx950, 256 | 256 / 8 | 512, 256 | BF16 | 256–1024 |
| `qwen4_35b_a3b_bf16_tuned_fmoe.csv` | gfx950, 256 | 257 / 9 | 512 | BF16 | 1 … 32768 |
| `*_gfx1201.csv` | gfx1201, 32 | 256 / 8 | 256, 128 | BF16, block FP8 | — |

**There are no `gfx942,304` rows for this shape in any dtype on origin/main.**
Open aiter#9326 would add five block-FP8 rows, `gfx942,304`, E=256/top-8/I=512,
M = 1024–16384, all 1-stage ASM `fmoe_bf16_blockscaleFp8_g1u1_*_64x256E`, and
deliberately leaves M ≤ 512 on the default heuristic. Its own serving check
(Qwen3.6-35B-A3B-FP8, MI300X VF, 1024→128) was described by its author as
decode-neutral.

Because the MoE shape is identical, rows for this key also serve
Qwen3.5-35B-A3B and Qwen3.6-35B-A3B. That widens the payoff and also the
chance that someone else tunes them first.

On the vLLM Triton side (`vllm/model_executor/layers/fused_moe/configs/`),
there is `E=256,N=256,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json`,
tuned for DeepSeek-V3's hidden size, but nothing for `E=256,N=512` on MI300X,
in FP8 or BF16. That matters only if the oracle picks Triton.

### How to add the rows

1. Write an untuned CSV under `aiter/configs/model_configs/`. Follow the
   existing pairing: append to `a8w8_blockscale_*_qwen3_5_35b.csv` for block
   FP8, as #9326 does, and use `qwen4_35b_a3b_bf16_*_fmoe.csv` for BF16. Use one
   line per token tier `1,2,4,…,512` with
   `2048,512,256,8,ActivationType.Silu,torch.bfloat16,<qa>,<qw>,<qtype>,1,0`.
   For FP8: `torch.float8_e4m3fnuz, torch.float8_e4m3fnuz,
   QuantType.per_1x128`. For BF16: `torch.bfloat16, torch.bfloat16,
   QuantType.No`. Repeat with `257,9` if shared-expert fusion is on, and with
   `256`/`128` for TP2/TP4.
2. On an MI300X (MI300X and MI325X both report 304 CUs, so the same rows
   apply), run
   `python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py -i <untuned> -o <tuned> -o2 <profile> --mp <n>`.
   Use a GPU lease (`gpu-lease`). Keep the tuned output separate from AITER's
   tracked file until the rows are reviewed. Keep the profile CSV as provenance
   under the experiment's data directory, not in AITER.
3. Do not duplicate #9326's five FP8 rows (M = 1024–16384). AITER's merge runs
   a duplicate-shape check, and two files carrying the same key rank against
   each other. Rebase on #9326, or tune only M ≤ 512 for FP8.
4. Validate with `AITER_CONFIG_FMOE=<merged.csv>` so vLLM picks the rows up
   without a new AITER pin. Then compare against default-heuristic rows at the
   same tiers, in the same session.

### Correctness and evidence

- Kernel: the tuner's per-candidate `err` against its reference
  (`--errRatio`), then `op_tests/test_moe_2stage.py` at the tuned shapes
  (`AITER_REBUILD=1` if kernels were built earlier).
- The ASM 1-stage gfx942 blockscale kernels that #9326 selects have open
  hazard fixes: [aiter#9287](https://github.com/ROCm/aiter/pull/9287)
  (`s_nop` before `fmoe_stage1` blockscale MFMA reads) and
  [aiter#9289](https://github.com/ROCm/aiter/pull/9289) (barriers before LDS
  reuse in gfx942 fmoe kernels). If the tuner picks those kernels for decode
  tiers, run accuracy checks with and without those fixes. **Not established:**
  whether the hazards affect any output.
- Model level: GSM8K with the merged rows against the default heuristic,
  matched in time. Then serving at concurrency 1-64 (decode tiers) and
  prefill-heavy inputs (to confirm that #9326's tiers are unaffected).
- **Inferred:** decode MoE at M ≤ 512 may already be near the heuristic's
  best. #9326's author states that the default "already matches or beats
  eager-tuned alternatives at low concurrency" on HIP-graph decode. The
  realistic outcome of this gap may be a negative result; it is worth
  recording either way.

### Cost and overlap

- **Cost.** One MI300X GPU for tuning (CK candidates JIT-build on first use),
  one more for the A/B, no vLLM code change. This continues the same author's
  aiter#6693 (Flash-Next block-FP8 rows, `gfx942,304`) and reuses that workflow.
- **Overlap.** aiter#9326 (gwokhou) owns the FP8 prefill tiers. The
  `apinge/sglang` fork has an open "[Qwen4] gfx942 fused MoE: gate-up with
  fused fp8 requant" (#109) on the SGLang side; it is a different mechanism
  (kernel change, not table rows) but the same shapes. Nobody was found
  tuning BF16 or decode-tier rows for this key on `gfx942,304`.
