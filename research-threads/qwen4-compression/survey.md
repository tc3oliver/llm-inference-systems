# Qwen4-35B-A3B compression and runtime techniques: a survey for one M4 Max

**Status: desk survey, 2026-12-05. Nothing on this page was measured for it.**
**Status of the shortlist (2026-12-07): all seven first experiments have been run or decided; the outcome of each is on its item below. The survey text itself was not revised.**
It ranks first experiments for phase 2 of the Qwen4 efficiency program. Labels follow
[`EVIDENCE.md`](../../EVIDENCE.md), plus one more:

- **Paper's claim**: a number the authors report about their own model and setup. It is a
  statement about their artifact, not evidence about Qwen4 on this machine.
- **Measured / Observed** appear only for rows already in this repository's `data/`, cited by file.
- **Derived**: arithmetic over the two above, with its assumptions in the same sentence.
- **UNVERIFIED**: seen only in a search-engine summary, not confirmed on the primary page.
  Kept so it is not re-searched, never quoted elsewhere.

Every "beats uniform quant" in the literature below is against uniform GPTQ, AWQ or RTN at the
same bits. None of the papers compares against a sensitivity-planned, imatrix-calibrated,
refined format like oQe or oQh. **Not established** anywhere: that any technique here beats
oQ4e or oQ4h-hc8 at the same bytes. That is what the shortlist is for.

Starting point and framing: the program's own article,
[量化、剪枝、KV Cache：新模型發布後的效率最佳化流程](https://meowcoder.com/study/261103-efficient-model-optimization/)
(2026-11-03). Two of its rules shape the ranking: compare any pruned model against an
equal-size quantized one, and measure on the deployment runtime, because a smaller checkpoint
can still decode slower.

## What this machine and model already say

Facts from earlier work, which decide what is worth trying. Model component sizes are from
[`../qwen4-mac-hf-release-survey.md`](../qwen4-mac-hf-release-survey.md) (Observed from the
BF16 safetensors headers).

1. **Routed experts are most of the memory but a minority of decode bytes.** Routed experts
   are 32.212B of 56.8B stored parameters; per token, top-8 of 256 per layer reads
   32.212B × 8/256 ≈ 1.01B of them. At oQ4e's 4.5 bpw that is about 0.57 GB per token.
   The trunk read every token (GDN 1.012B, QSA attention 0.286B, HC 0.343B, shared expert
   0.126B, `lm_head` 0.509B, router 0.021B) is about 2.3B parameters, and oQ4e stores it
   at about 8 bits (head 6) per the HF survey table: about 2.3 GB per token. The n-gram tables
   and `embed_tokens` are row gathers and cost almost nothing per token. **Derived**, assuming
   every trunk weight is read once per decoded token, MTP off: routed experts are about 20% of
   oQ4e's per-token weight bytes, the GDN projections alone about 37%.
   **Inferred, not established:** that decode time follows these bytes. The fusion work in
   this thread showed launch count matters too ([`../qwen4-mac/decode-fusion-control.md`](../qwen4-mac/decode-fusion-control.md)).
2. **Long-context KV barely moves decode.** Median decode tok/s on oQ4e is 117.6 / 105.9 /
   104.0 at 1K / 8K / 32K, and 100.6 / 92.7 / 91.4 on oQ4h-hc8 (**Measured**,
   `../qwen4-mac/data/raw/fusion-control/`, quoted in [`../qwen4-mac/qsa-long-decode.md`](../qwen4-mac/qsa-long-decode.md)).
   8K to 32K costs 1.4% to 1.8% (Derived). The 10 QSA layers read a bounded block budget
   after 2048 tokens, and BF16 KV is about 0.69 GB at 32K and 2.77 GB at 128K (Derived in the
   HF survey). So KV compression has little decode or memory headroom here below ~128K.
3. **Lowering bits can cost speed by leaving a fused kernel.** HC projections below 8-bit
   g64 fall out of `hc_fused`; pinning them to 8 bits made oQ3.5e-hc8 decode 12.5% faster at
   1K with MTP on (**Measured**, [`../qwen4-mac/hc-floor-mtp.md`](../qwen4-mac/hc-floor-mtp.md)).
   Any bit change below needs its fused-path eligibility checked first. Per
   [`../qwen4-mac/decode-path-map.md`](../qwen4-mac/decode-path-map.md) (read from code), the
   GDN path runs its four input projections as one quantized matvec, affine, group 32/64/128,
   with shared bits across the four.
4. **Quality is cheap to grade.** `tools/quant_kl` against the cached BF16 reference covers
   32,704 positions in four categories; the oQ4h-hc8 row took 60 s and records mean KL
   0.0282 against oQ4e's 0.0308 (**Measured**, `../qwen4-mac/data/quality/kl-*.jsonl`). The
   task suite (`../qwen4-mac/data/quality/oq4h-hc8.jsonl`, 567 rows) covers tool calling and
   the other release tasks.
5. **Memory tiers.** oQ4h-hc8 does not load under a 32 GB cap; oQ3.5h-hc8 completes 5 of 6
   ([`../qwen4-mac/release/card-claims-audit.md`](../qwen4-mac/release/card-claims-audit.md)).
   A compression that pushes a protected-trunk, MTP-keeping build safely under 32 GB has a
   concrete user, and that is where expert-count reduction pays.
6. **Runtime knobs that exist.** In the oMLX tree used by this thread, the vendored
   `qwen4_exp` config carries `num_experts_per_tok` and a separate `mtp_num_experts_per_tok`,
   and `model_settings.py` has a `turboquant_kv_bits` setting (2 to 8 bits). Read from source;
   whether either takes effect on Qwen4's QSA cache or router is **not established**.

## Techniques

Columns: what the source claims and on which model; the quality cost the source reports; open
code; feasibility here (64 GB unified memory, MLX/oMLX, kernels needed); whether it plausibly
beats a same-size pure-quant model of this model. "Plausibly" is a judgment, not a result.

### MoE expert pruning, merging and sharing

| technique | claim (paper's) and model | quality cost (paper's) | code | here | beats same-size quant? |
|---|---|---|---|---|---|
| **REAP**, router-weighted expert activation pruning ([2510.13999](https://arxiv.org/html/2510.13999v3), ICLR 2026) | Qwen3-30B-A3B, Eval+ 0.814 → 0.797 at 25% and 0.780 at 50% of experts removed; LiveCode 0.302 → 0.304 / 0.302 | MC average 0.721 → 0.665 (25%) → 0.503 (50%); the authors say MC and perplexity "are not necessarily good proxies" for generation | [CerebrasResearch/reap](https://github.com/CerebrasResearch/reap); [llm-compressor recipe](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/reap_expert_pruning/) | Pruned checkpoint is the same format with fewer experts, so no new kernel. Calibration needs router and expert-output statistics from the BF16 model (113.65 GB), which does not fit; it has to stream one layer at a time as oQ calibration already does. No Qwen4 or MLX port of the scorer found | **Only below ~4 bits, per the paper's own Table A5** (Qwen3-30B-A3B, Eval+): W4 full 80.5 at 25% size beats W16 with half the experts 78.0 at 50%; W4 with half the experts 77.6 vs W2 full 28.6, both at 12.5%. Caption: "quantization outperforms expert pruning up to 4-bit weights". No point exists for 4-bit + 25% pruning vs 3-bit unpruned |
| **EAN**, expert activation norm (Jaiswal et al., [2504.05586](https://arxiv.org/abs/2504.05586)) | In REAP's Table 2 on Qwen3-30B-A3B: Eval+ 0.797 (25%), 0.753 (50%) | MC 0.603 / 0.493 | none linked | Same as REAP, simpler score | Same as REAP. "Strongest of 16 criteria" is UNVERIFIED |
| Frequency pruning (baseline in REAP) | Qwen3-30B-A3B Eval+ 0.805 (25%), 0.668 (50%) | MC 0.600 / 0.483 | in REAP repo | Trivial to score | Worse than REAP at 50% |
| **MAN / MSAN** scoring ([2606.15716](https://arxiv.org/html/2606.15716v1)) | "improve average performance by 4.0 points on average and up to 8.8 points over the strongest baseline" | Qwen3-30B-A3B-Instruct-2507 HumanEval 0.939 → 0.000 at 50% with MAN | none | Score only | Not compared |
| **Super Experts** ([2507.23279](https://arxiv.org/abs/2507.23279), ICLR 2026) | Not a compression method: on Qwen3-30B-A3B, pruning 3 of 6,144 experts makes the model "generate repetitive and uninformative outputs" | — | [ZunhaiSu/Super-Experts-Profilling](https://github.com/ZunhaiSu/Super-Experts-Profilling) | Cheap scan; a gate before any pruning or low-bit expert plan | n/a |
| **Prune, Don't Merge** ([2611.12240](https://arxiv.org/abs/2611.12240)) | Qwen3-30B-A3B-2507 and a hybrid model: at 25%, REAP keeps 93.6% of generative quality vs 62.5% for REAM | Losses are mostly hard failures (invalid JSON, runaway generation) | none | Says what to grade: tool JSON validity, runaway rate | — |
| Over-dispersed MoE / MESA ([2609.04453](https://arxiv.org/abs/2609.04453)) | gpt-oss-20B, Mixtral: "smallest worst-case degradation" at 25% | activation-aware scoring loses 18 points on GPQA | none | — | — |
| **SlimWise** ([2609.34117](https://arxiv.org/abs/2609.34117)) | Qwen3.6-35B-A3B: decode "up to 1.81x at 50% expert pruning with minimal accuracy loss", separate prefill and decode expert sets | not quantified in abstract | none | Serving setup, two expert sets resident; the speedup is not single-stream evidence | — |
| HC-SMoE ([2410.08589](https://arxiv.org/abs/2410.08589)), M-SMoE, Sub-MoE ([2506.23266](https://arxiv.org/abs/2506.23266)), REAM ([2604.04356](https://arxiv.org/abs/2604.04356)), MoRA ([2610.00367](https://arxiv.org/abs/2610.00367)), PRIME ([2610.13982](https://arxiv.org/abs/2610.13982)) — merging | In REAP's Table 2, Qwen3-30B-A3B at 50%: HC-SMoE Eval+ 0.543, M-SMoE 0.590 (REAP 0.780). Sub-MoE: Mixtral keeps "96%\|86%" at 25% / 50% | Merging tends to look good on MC and perplexity, poor on generation (REAP, 2611.12240) | [HC-SMoE](https://github.com/wazenmai/HC-SMoE); others "will be released" or placeholders | A merged expert must be re-quantized; more work than pruning, worse evidence | Unlikely |
| MoBE shared-basis experts ([2508.05257](https://arxiv.org/abs/2508.05257), ICLR 2026) | Qwen3-235B, DeepSeek-V3, Kimi-K2: "24%-30% with only 1%-2% accuracy drop" | as stated | UNVERIFIED repo | New weight layout, new kernel | Not compared |
| **ProQuant** ([2610.30779](https://arxiv.org/abs/2610.30779)) | Expert removal as a 0-bit option in a joint ILP with bit widths; no numbers in abstract | — | [ThrowBug/ProQuant](https://github.com/ThrowBug/ProQuant.git) | Allocation is offline arithmetic; output can be an affine plan | Against mixed-precision PTQ; budget matching not stated |
| Collaborative compression ([2509.25689](https://arxiv.org/abs/2509.25689)) | DeepSeek-V3 1.3 TB → 103 GB, "higher accuracy than uniform low-bit quantization" | — | none | — | Direction yes, size matching not shown |

### Dynamic compute: adaptive top-k, expert skipping, layer skip

| technique | claim (paper's) and model | quality cost | code | here | beats same-size quant? |
|---|---|---|---|---|---|
| **Static k reduction** as the baseline ([2610.28369](https://arxiv.org/abs/2610.28369), "Don't Skip the Baseline") | Gemma4-26B-A4B, Qwen3-30B-A3B, Qwen3-VL: the dynamic methods "often underperform the baseline and achieved gains, when present, are minor"; recommends "a calibration-free per-modality static k reduction" | no numbers in abstract | none | A config value (`num_experts_per_tok`, and `mtp_num_experts_per_tok` for the head). Derived from item 1: 8 → 6 removes about 0.14 GB of about 2.9 GB per token, ~5% of oQ4e's decode bytes. No memory saving | Orthogonal to size; it trades quality for decode bytes |
| Ban&Pick ([2509.06346](https://arxiv.org/abs/2509.06346)) | Qwen3-30B-A3B AIME24 80.67 → 84.66, GPQA-D 65.66 → 68.18, "1.25x under the vLLM" | gains, per the paper | none | Needs key-expert identification; same knob | — |
| BEAM ([2605.14438](https://arxiv.org/abs/2605.14438)) | "retains over 98%", MoE-layer FLOPs down "up to 85%", "up to 2.5× faster decoding"; model UNVERIFIED | — | CUDA kernel, no repo | Trained mask plus a kernel | — |
| OEA ([2511.02237](https://arxiv.org/abs/2511.02237)) | Qwen3-30B: MoE-layer decode latency −39% at batch 16 | — | none | Batch-dependent; single-stream here | — |
| Replacement operators ([2610.41366](https://arxiv.org/abs/2610.41366)) | At 25%, "92-97% of dense multiple-choice accuracy but only 5-65% of GSM8K and 0-17% of code" | severe on generation | none | Warning about MC-only grading | — |
| Layer skipping, early exit | Primary sources not opened for this survey | — | — | Interacts with MTP verify (bit-identity between decode and verify rows, `decode-path-map.md`) | not assessed |

### Mixed precision, sensitivity and low-bit formats

| technique | claim (paper's) and model | quality cost | code | here | beats same-size quant? |
|---|---|---|---|---|---|
| **GDN at 4 bits** (Minima, [2609.04098](https://arxiv.org/abs/2609.04098)) | Qwen3.8-27B with every linear layer, GDN included, NVFP4 W4A4: "matches BF16 within seed noise (5-task average -0.52)"; "the supposedly fragile gate projections are the least sensitive" | within noise, per the paper | HF checkpoint only | Weight-only affine 4-bit GDN is supported by the fused GDN matvec (item 3), so no new kernel; the eligibility at 4 bits still needs checking. Derived from item 1: GDN 8.5 → 4.5 bpw (scales included) saves about 0.5 GB per decoded token on oQ4e (~17%), and the same ~0.5 GB of memory | **Most plausible same-size win for decode speed**: the bytes it frees are in the per-token path, unlike expert bytes |
| AlphaQ, calibration-free expert bits ([2606.04980](https://arxiv.org/html/2606.04980)) | Qwen3-30B-A3B at 2.5 bits: PPL 10.29 → 9.27, accuracy 68.76 → 69.56 vs uniform GPTQ | modest at 2.5 bits | [Superone77/AlphaQ](https://github.com/Superone77/AlphaQ) | Weight-spectrum metric, minutes on a Mac. MLX `gather_qmm` takes one bit width per stacked (layer, role), so per-expert bits mean splitting stacks (Inferred) | Shown vs GPTQ only, at ≤3.5 bits |
| GEMQ ([2605.23078](https://arxiv.org/html/2605.23078)) | Mixtral at 2.5 bits per expert: PPL 6.10 → 5.03; low-bit quantization reroutes ">40%" of Mixtral tokens at 1.5 bits | zero-shot 65.49 → 65.13 at 2.5 bits | [jndeng/GEMQ](https://github.com/jndeng/GEMQ) | Router fine-tuning is CUDA code | ≤3 bits only |
| **MODE**, modality-aware expert bits ([2606.17118](https://arxiv.org/html/2606.17118)) | Qwen3-VL-30B-A3B 10-benchmark average: W3 62.98 → 69.81 (BF16 72.65) | — | [MingZwhy/MODE](https://github.com/MingZwhy/MODE) | Relevant because oQ calibrates on text only and Qwen4 has a vision tower. Deploys through BitBLAS (CUDA); the frequency statistic ports | vs GPTQ |
| BitsMoE ([2606.00079](https://arxiv.org/abs/2606.00079)) | Qwen3-30B-A3B at 2 bits: "64.29% average", "+2.80" over GEMQ | — | [zjiayu064/BitsMoE](https://github.com/zjiayu064/BitsMoE) | Shared spectral basis, new kernel | 2 bits only |
| MxMoE ([2505.05799](https://arxiv.org/abs/2505.05799)) | "2.4 lower Wikitext-2 perplexity than GPTQ at 2.25-bit" | — | [cat538/MxMoE](https://github.com/cat538/MxMoE) | GPU kernel co-design | ≤2.25 bits |
| QuantMoE-Bench ([2406.08155](https://arxiv.org/abs/2406.08155)) | fine-grained mixed precision "65.35%" vs GPTQ "64.30%"; shared experts "potentially needing higher precision" | — | [UNITES-Lab/moe-quantization](https://github.com/UNITES-Lab/moe-quantization) | Shared expert is 0.126B; protecting it costs little | marginal |
| MoEQuant ([2505.03804](https://arxiv.org/abs/2505.03804)), EAQuant ([2506.13329](https://arxiv.org/abs/2506.13329)) | expert-balanced calibration; DeepSeekMoE-16B 4-bit ">10 points" HumanEval (MoEQuant) | — | [EAQuant](https://github.com/darren-fzq1/EAQuant) | Balanced calibration ports to oQ's imatrix step | vs plain PTQ |
| SliM-LLM ([2405.14917](https://arxiv.org/abs/2405.14917)), AMQ ([2509.12019](https://arxiv.org/abs/2509.12019)) | 2-bit LLaMA-7B perplexity "48%" lower (SliM); AMQ is dense-only | — | linked from abstracts | Per-group bits have no MLX kernel | 2 bits |
| mlx-optiq ([PyPI](https://pypi.org/project/mlx-optiq/)), `mlx_lm.dynamic_quant` ([docs](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LEARNED_QUANTS.md)) | optiq: "beats uniform 4-bit at the same size", no numbers; dynamic_quant: 4/5-bit split in "[4.5, 5.5]" bpw | — | native MLX | Both are coarser versions of what oQe already does | Not vs oQe |
| QTIP ([2406.11235](https://arxiv.org/html/2406.11235v4)), AQLM ([2401.06118](https://arxiv.org/abs/2401.06118)), VPTQ ([2409.17066](https://arxiv.org/abs/2409.17066)) | Llama-2-70B WikiText2 PPL at 2 bits: QTIP 3.70, QuIP# 3.91, AQLM 3.83; at 3 bits 3.26 / 3.35 / 3.36 (FP16 3.12), per QTIP | margin small at 3 bits; QTIP reports AQLM decoding at 8.78 tok/s vs QTIP 23.5 on 70B | [qtip](https://github.com/Cornell-RelaxML/qtip) | No MLX port; the only Metal trellis kernels found are JANGHT's (below) | Only below ~3 bits |
| JANGHT, Hadamard + trellis ([vmlx-swift doc](https://github.com/osaurus-ai/vmlx-swift/blob/main/Q38-JANGHT-LOWBIT-SWIFT.md)) | The doc: "No real bundle has been loaded or verified" on its synthetic-weight check. The published Qwen4 JANGHT3.0 card reports mean KL 0.184 at 2.21 bpw experts (Reported, HF survey) | — | osaurus-ai/vmlx-swift | Metal kernels exist, already for `qwen4_exp`; oMLX does not load the format | Possibly below 3 bits; not at 3.5 to 4 |

### Recovery: distillation, QAT, LoRA

| technique | claim (source's) | code | here | beats same-size quant? |
|---|---|---|---|---|
| **DWQ** (`mlx_lm.dwq`, [docs](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LEARNED_QUANTS.md)) | Learns scales and biases against a teacher by KL; "works best when distilling to 2–4 bit"; group 32 "can work much better". No numbers | mlx-lm | Output format unchanged, so oMLX serves it. Teacher logits can be precomputed (`--targets-only`), so teacher and student need not be resident together. Teacher cannot be BF16 (113 GB); an 8-bit teacher with the table on SSD is about 40 GB resident (Derived in the HF survey). mlx-lm `main` has no `qwen4_moe` (HF survey), so training needs the mlx-vlm model class or a port; whether its HC, GDN and MTP modules train is **not established**. Applies to affine oQe; oQh's rotated format is not what DWQ trains | The one lever that adds information rather than re-spending bytes. Unproven here |
| EfficientQAT ([2407.11062](https://arxiv.org/abs/2407.11062)) | 2-bit Llama-2-70B "on a single A100-80GB GPU in 41 hours", "69.48 vs. 72.41" | [OpenGVLab/EfficientQAT](https://github.com/OpenGVLab/EfficientQAT) | CUDA only; block-wise training is conceivable on 64 GB but there is no port | vs PTQ |
| MoE-Pruner ([2410.12013](https://arxiv.org/abs/2410.12013)) | Mixtral-8x7B at 50% sparsity keeps "99% of the performance" after expert-wise distillation | none linked | Distillation step is the costly part | — |
| LoRA recovery after pruning | No Qwen4-scale primary source opened | — | Training memory for a 35B MoE on 64 GB is the constraint (Inferred) | not assessed |

### KV cache, recurrent state, visual tokens

| technique | claim (paper's) and model | code | here | relevance |
|---|---|---|---|---|
| KIVI ([2402.02750](https://arxiv.org/abs/2402.02750)) | 2-bit KV: "2.6× less peak memory", "2.35× ∼ 3.47× throughput" | CUDA | no MLX port found | Low: item 2 |
| KVQuant ([2401.18079](https://arxiv.org/abs/2401.18079)) | "< 0.1 perplexity degradation with 3-bit" on LLaMA-7B | CUDA | none | Low |
| **TurboQuant** ([2504.19874](https://arxiv.org/abs/2504.19874), ICLR 2026) | "absolute quality neutrality with 3.5 bits per channel" | community [turboquant-mlx](https://github.com/arozanov/turboquant-mlx), not reviewed | oMLX has a `turboquant_kv_bits` setting (item 6) | Memory only, at ≥128K contexts |
| mlx-lm `--kv-bits` / oMLX KV compression | No claim. mlx-lm quantizes only caches with `to_quantized`; `ArraysCache` (GDN) has none, so GDN state is skipped ([cache.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py)) | stock | available | Same as above |
| SnapKV ([2404.14469](https://arxiv.org/abs/2404.14469)), H2O ([2306.14048](https://arxiv.org/abs/2306.14048)) eviction | SnapKV at 16K: "3.6x" generation speed, "8.2x" memory | HF/CUDA | none | QSA already sparsifies attention reads; lossy for no clear headroom |
| Recurrent-state quantization: Quamba2 ([2503.22879](https://arxiv.org/abs/2503.22879)), Q-Mamba ([ACL Findings 2025](https://aclanthology.org/2025.findings-acl.551/)), scale-state feedback ([2610.15139](https://arxiv.org/abs/2610.15139)) | Quamba2: "~4×" memory, "1.6%" drop. Q-Mamba 4-bit state: "2.13% average accuracy degradation". 2610.15139: group-wise INT4 state at 32K is "no better than discarding the state" | [Quamba](https://github.com/enyac-group/Quamba) | The GDN state is ~63 MB fixed (HF survey); the mlx-lm `gated_delta` fast path requires a float32 state (read from source by this survey), so quantizing it means a new kernel | Negligible: ~63 MB |
| Visual tokens: FastV ([2403.06764](https://arxiv.org/abs/2403.06764)), VisionZip ([2412.04467](https://arxiv.org/abs/2412.04467)), CDPruner ([2506.10967](https://arxiv.org/abs/2506.10967)); taxonomy in the [ACL 2026 survey](https://aclanthology.org/2026.acl-long.328/) | FastV: about 45% fewer FLOPs on LLaVA-1.5-13B; VisionZip: "prefilling time by 8x"; CDPruner: "FLOPs by 95%", "94%" accuracy kept (LLaVA) | linked | none in mlx-vlm or oMLX. The Qwen-VL processor's `max_pixels` already caps image tokens without code | Prefill only, image prompts only; not a model compression |

### Kernels and speculative decoding

| technique | claim | code | here |
|---|---|---|---|
| Fused routed experts, GDN step kernel, HC fusion | This thread's own results: oQh fused routed path 9% to 10% faster with MTP off (**Measured**, [`oqh-fusion-fix.md`](../qwen4-mac/oqh-fusion-fix.md)) | jundot/omlx#5998 (open at the time of writing), #6000 (merged 2026-12-06) | Done; remaining unfused ops are ranked in `decode-path-map.md` (status 2026-12-09: the top-k fold gained 1.1% to 1.5%, [`oqh-topk-fold.md`](../qwen4-mac/oqh-topk-fold.md); the QSA, PLE and dense-leftover items were estimated no-go, [`fusion-estimate-qsa-ple.md`](../qwen4-mac/fusion-estimate-qsa-ple.md)) |
| DFlash block-diffusion drafter ([2602.06036](https://arxiv.org/abs/2602.06036)) | "over 6x lossless", "up to 2.5x" over EAGLE-3 (paper's claim) | [z-lab/dflash](https://github.com/z-lab/dflash), MLX backend for the Qwen3.5/3.6 family | No Qwen4 drafter; one would need training. JANG builds ship a "DFlash2" drafter for Osaurus (HF survey). Competes with MTP depth 1, which is already the best MTP setting here ([`mtp-tuning.md`](../qwen4-mac/mtp-tuning.md)) |
| EAGLE-3 ([2503.01840](https://arxiv.org/abs/2503.01840)) | up to "6.5x" | SGLang | Drafter training; overlaps MTP |
| SSD expert offload (LLM in a flash, [2312.11514](https://arxiv.org/abs/2312.11514)) | "up to twice the size of the available DRAM" | — | Not needed at 64 GB; relevant only to the 24/32 GB tiers, where the n-gram table offload already exists |

## Ranked shortlist of first experiments

Ranked by expected value per GPU hour on this machine, given the facts above. Costs are
estimates of M4 Max time, not records: a `quant_kl` pass is about a minute (item 4), a
three-round matched speed pair at two prompt lengths about an hour by the scale of the earlier
grids, an oQ rebuild a few hours (no build time is recorded in `data/`). Every experiment
keeps the house method: predeclared reading rule, matched-in-time pairs, KL plus the task suite,
and both oQ4e and oQ4h-hc8 as controls.

1. **GDN projections from 8 bits to 4 to 5 bits.**
   - Outcome ([`gdn-bits.md`](gdn-bits.md), 2026-12-06): negative. MTP-off decode rose 6% to 8%, under half the
     byte cut, and KL rose 1.22x (5-bit) to 1.58x (4-bit), past the 1.10x line.
   - Question: at the same oQ level, does lowering only the 30 GDN layers' projections to 4-bit
     (and separately 5-bit) g64 raise decode tok/s by at least 5% at 1K and 8K, with mean KL at
     most 1.10 × the 8-bit-GDN build? Falsified if the speed-up is under 5% or KL exceeds that.
   - Why first: the GDN projections are about 37% of per-token decode bytes (Derived, item 1),
     the fused GDN matvec takes affine weights (item 3), and Minima reports 4-bit GDN within
     noise on a related hybrid (paper's claim). It is a same-size or smaller model that should
     be faster, which is the comparison the program cares about.
   - Gate before timing: confirm the 4-bit GDN projections are still served by the fused path
     (a dispatch probe like `scripts/hc-fused-probe`).
   - Cost: 2 rebuilds plus KL plus one matched speed pair with MTP off and depth 1, about 6 to 8 h.
2. **Static top-k reduction, per modality.**
   - Outcome ([`topk-reduction.md`](topk-reduction.md), 2026-12-06): no k-reduced arm counts; MTP-off gains of 1.6% to 3.9% came at 5.1 times the KL.
   - Question: on oQ4h-hc8, does `num_experts_per_tok` 8 → 7 → 6 (head kept at 8, then
     reduced) raise decode tok/s by at least 4% at k=6, with mean KL at most 1.5 × k=8 and no
     loss in tool-call JSON validity? Separate reading for image prompts.
   - Why: a config change on a copy of the checkpoint, no rebuild; 2610.28369 says this static
     baseline is what dynamic methods fail to beat. Expected gain is small (~5% of bytes at
     k=6, Derived), so it doubles as a calibration of how decode time responds to expert bytes.
   - Watch: MTP acceptance, since the head's own top-k shapes drafts.
   - Cost: KL at three k values plus one speed grid, about 2 to 3 h.
3. **REAP 25% expert pruning against the equal-byte oQ level, gated by a Super Experts scan.**
   - Outcome ([`reap-pruning.md`](reap-pruning.md), [`combo-reap-ple.md`](combo-reap-ple.md), [`expert-pruning-revisit.md`](expert-pruning-revisit.md), 2026-12-06 to 07): P25 loses to the same-size lower-bit control on KL; P19 is mixed and with PLE2 is not a release candidate; the 224-expert arm did not beat the size-nearest PLE3 build on KL. Pruning is a size tier argument only.
   - Question: at equal routed-expert bytes, does REAP-25% + oQ4h beat the unpruned build at the
     lower bit level (oQ3.5h-hc8 or the oQ level whose expert bytes match) on mean KL, tool-call
     validity and runaway rate? Falsified if it does not win on KL and on the task suite. REAP's
     own Table A5 predicts the unpruned quant wins at ≥4 bits; this tests the 3.5-bit region it
     did not cover, which is what decides the 32 GB tier (item 5).
   - Derived: 25% of routed experts at 4.5 bpw is about 4.5 GB, enough to move a protected-trunk,
     MTP-keeping build well under the 32 GB cap.
   - Engineering first: a layer-streaming REAP scorer for `qwen4_exp` (the BF16 model does not
     fit), expert-index remap with the router, and a Super Experts scan that excludes any expert
     whose removal the scan flags.
   - Cost: scoring pass about 3 to 5 h (one BF16 layer at a time over a calibration set), one
     rebuild, KL plus task suite plus 32 GB-cap load check, about 10 to 12 h in all.
4. **Lower-bit `lm_head` and shared-expert protection, priced in decode bytes.**
   - Outcome ([`gdn-bits.md`](gdn-bits.md), [`allocator-v2.md`](allocator-v2.md), 2026-12-06 to 07): the 4-bit `lm_head` (`head4`) is a width-only option with no penalty resolved at n = 400; the shared-expert half was not separately run.
   - Question: does `lm_head` at 4-bit g64 instead of 6-bit change mean KL by less than 5% and
     raise decode by at least 2%? `lm_head` is about 0.41 GB per token at 6.5 bpw (Derived).
     Bundle with QuantMoE-Bench's shared-expert point: read the bits the shared expert holds in
     each build; if below 8, does raising it to 8 (about +0.06 GB from 4.5 bpw) lower KL measurably?
   - Cost: 2 rebuilds plus KL plus one speed pair, about 5 h. Can share a session with item 1.
5. **Image-aware calibration for expert bits (MODE / AlphaQ signals inside oQ).**
   - Outcome ([`image-calibration.md`](image-calibration.md), 2026-12-07): the layer ranking moves (rho 0.86 to 0.87) but the experiment is parked; the vision eval here cannot resolve the effect.
   - Question: does adding image-token batches to oQ's calibration (MODE's per-modality
     frequency) improve the vision task score and image-prompt KL at the same size, without
     raising text KL by more than 5%? Falsified if vision scores do not move beyond the noise of
     the existing vision set (`../qwen4-mac/data/quality/vision/`).
   - Constraint: bits can change per (layer, role) stack, not per expert, without splitting
     stacks (Inferred from `gather_qmm`'s one-width-per-call design).
   - Cost: an image-prompt KL reference (needs a BF16 streamed pass on image prompts), one
     rebuild, KL plus vision tasks: about 6 to 8 h.
6. **DWQ on oQ3.5e-hc8, feasibility first.**
   - Outcome ([`dwq-feasibility.md`](dwq-feasibility.md), [`dwq.md`](dwq.md), [`dwq-diagnosis.md`](dwq-diagnosis.md), 2026-12-06 to 07): ported on oQ4e (not oQ3.5e); no run reached the 15% line; closed at this budget.
   - Question 1 (go/no-go, about 1 h): can `mlx_lm.dwq`'s loop run one step on a Qwen4 student
     through the mlx-vlm model class within 51 GiB, with teacher targets precomputed from an
     8-bit, table-offloaded teacher?
   - Question 2: does DWQ lower mean KL by at least 15% at unchanged bytes and speed? Falsified
     below 15%.
   - Cost: target generation plus training, likely 10 to 20 h; ranked low because the port risk
     is unknown, not because the upside is small.
7. **KV quantization at long context, as a memory claim only.**
   - Outcome ([`kv-state-quant.md`](kv-state-quant.md), [`kv-quant-engaged.md`](kv-quant-engaged.md), 2026-12-06 to 07): the first five arms were inert; once engaged it costs no measurable TTFT at 65K or 131K and retrieval did not collapse, but the served-request memory saving was not resolved.
   - Question: does oMLX's `turboquant_kv_bits` 4 (or Affine8 KV) take effect on the QSA cache,
     and at 128K does it cut peak memory by at least 1 GB with decode within 2% and
     long-context KL within 5%? Item 2 predicts no decode benefit below 128K.
   - Cost: about 2 to 3 h, most of it 128K prefill.

Not shortlisted, and why: merging (worse generative evidence than pruning, and forces
re-quantization); trellis or vector formats (only win below ~3 bits and need a kernel port);
recurrent-state quantization (63 MB of state, and a float32-only kernel); trained drafters
(DFlash, EAGLE-3) and learned skipping (BEAM) until items 1 and 2 show how much decode headroom
is left; visual-token pruning (prefill only, and `max_pixels` already exists).

## Sources

Primary pages opened for this survey are linked inline in each row. The model's component
sizes, the published-checkpoint table and the oMLX source references are in
[`../qwen4-mac-hf-release-survey.md`](../qwen4-mac-hf-release-survey.md); local measurements are
cited by file in `../qwen4-mac/`.
