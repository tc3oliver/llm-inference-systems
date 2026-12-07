# FP8 trunk for Qwen4-35B-A3B on MI300X: build and smoke load

**Status: graded 2026-12-07 against the predeclared rules below. Decision: drop (see
[`DECISION-fp8-trunk.md`](DECISION-fp8-trunk.md)). Trunk A costs quality on every gate and is slower, not faster.**
This is candidate 1 from [`hf-model-survey.md`](hf-model-survey.md#ranked-release-ideas-for-mi300x). Its data is
in [`data/raw/fp8-trunk/`](data/raw/fp8-trunk/), described in [`data/README.md`](data/README.md#rawfp8-trunk).
Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).

## Result

- **Variant A** puts the main decoder trunk (GDN, QSA, indexer, shared expert) in block FP8 and leaves `lm_head`
  BF16. It loads in `vllm/vllm-openai-rocm:qwen4` on one MI300X. All 170 trunk linears of the target set are built
  as FP8 block-scaled linears, and it produces coherent completions (**Observed**).
- **Variant B** is A plus a block-FP8 `lm_head`. It does not load: "There is no module or parameter named
  'lm_head.weight_scale_inv'" (**Observed**). This vLLM's `Fp8Config` quantizes only `LinearBase` and MoE layers,
  so `ParallelLMHead` stays unquantized. Its online `lm_head` path refuses per-block FP8 and accepts only
  per-channel FP8 or int4 (`quantization/online/base.py`, **Observed in source**). Passing an online
  `fp8_per_channel` target for `lm_head` on top of A loaded, but it left `lm_head` BF16 without an error
  (**Observed**, `smoke.jsonl` row `trunkA+online-lm_head`). An FP8 `lm_head` therefore needs a runtime change in the
  fork; a checkpoint change cannot provide it.
- **Bytes (Derived, `bytes.csv`).** At batch 1 with MTP off, A reads 4.22 GB of weights per token against 5.64 GB
  for the official FP8, which is −25.1%. B would read 3.71 GB (−34.2%). Stored size drops only from 60.16 GB to
  58.75 GB for A (−1.41 GB) and to 58.24 GB for B.

## Method

`scripts/make_fp8_trunk.py` reads the official FP8 checkpoint (revision `4d35041fcd01`) and writes a new one.

**Convention, copied from the experts (Observed).** For an expert weight `[512, 2048]` stored as `float8_e4m3fn`,
the checkpoint has `weight_scale_inv` of shape `[4, 16]` in float32. Every 128×128 block of the quantized weight
has max |q| = 448.0, so `weight_scale_inv = block amax / 448` and dequant = q × `weight_scale_inv`. The script
applies the same rule to the BF16 source weights, with round-to-nearest and no calibration. The scale tensor is
named `<name>.weight_scale_inv` and placed in the same shard.

**Quantized (main decoder only):** per-layer counts in `manifest-trunkA.json`.

| Tensor | Count | Shape |
|---|---:|---|
| `linear_attn.in_proj_qkv`, `in_proj_z`, `out_proj` | 30 each | [8192,2048], [4096,2048], [2048,4096] |
| `self_attn.q_proj`, `k_proj`, `v_proj`, `o_proj` | 10 each | [8192,2048], [512,2048] ×2, [2048,4096] |
| `self_attn.indexer.index_qk_proj` | 10 | [640,2048] |
| `mlp.shared_expert.gate_proj`, `up_proj`, `down_proj` | 40 each | [512,2048] ×2, [2048,512] |
| `lm_head` (B only) | 1 | [248320,2048] |

That is 260 tensors in A and 261 in B. Seven of the 33 shards were rewritten and 26 were copied, then compared byte
for byte. A read-back check over B's rewritten shards found all 16,340 untouched tensors bit-identical to the source
(**Observed**).

**Kept BF16, by choice:**

- `in_proj_a` and `in_proj_b` are [32, 2048], about 3.9M parameters across 30 layers, or 0.27% of the quantized
  bytes. Their N is not a multiple of 128, and vLLM's `in_proj_ba` does not take block FP8.
- Also kept: router `mlp.gate`, `shared_expert_gate`, `conv1d`, every hyper-connection tensor, `embed_tokens`, the
  PLE block (FP8 table and BF16 `key/value_proj`), norms and vision.

**MTP is unchanged in both variants.** MTP does not enter the main model's next-token distribution, which is what
the KL instrument grades. Quantizing its trunk could move only draft acceptance. Keeping it fixed means a KL change
comes from the main trunk alone, and a speed change with MTP on is not confounded by a different drafter. An MTP
trunk variant is a separate arm if acceptance turns out to matter.

`config.json` changes in one place only: the quantized modules are removed from
`quantization_config.modules_to_not_convert`. A has 549 entries left and B has 548, against 809 in the source.
Everything else, including tokenizer files and remote code, is copied unchanged. The outputs live outside the
repository, in the lab data area, as `Qwen4-35B-A3B-FP8-trunk{A,B}/`.

**Weight-space error (Observed, not a quality measure).** The dequantized weight's relative RMSE against BF16 has a
median of 0.0263 and a maximum of 0.0265 (`layers.7.self_attn.k_proj`). This is uniform across tensors, as
round-to-nearest E4M3 would predict. It says nothing about KL.

## Bytes

From the official checkpoint's safetensors headers (**Observed**), the main-model components the arithmetic uses
are: routed experts 32.22 GB FP8, main trunk 3.616 GB BF16, and `lm_head` 1.017 GB BF16. The table below is
**Derived**, with assumptions: batch 1, MTP off, every trunk linear read once per token, the 8 of 256 routed experts
per layer read, and the embedding and PLE-table gathers counted as zero.

| Arm | Stored shards | Per-token weight bytes | vs official |
|---|---:|---:|---:|
| `Qwen/Qwen4-35B-A3B-FP8` | 60.157 GB | 5.640 GB | |
| A (trunk) | 58.748 GB | 4.222 GB | −25.1% |
| B (trunk + `lm_head`), does not load | 58.239 GB | 3.714 GB | −34.2% |

The quantized tensors drop from 2.836 GB to 1.419 GB in A, scales included. With `lm_head` they drop from 3.854 GB
to 1.927 GB.

**Inferred, not established:** that MI300X decode time at batch 1 falls with these bytes. With AITER off, the trunk
runs on `TritonFp8BlockScaledMMKernel`. A Triton FP8 GEMM at M=1 is not obviously faster than the BF16 GEMM it
replaces, and the decode step may be bound by launch count rather than bandwidth. Only a matched-in-time speed run
answers this.

## Load evidence

All from `data/raw/fp8-trunk/smoke.jsonl` (**Observed**). Each run took one leased GPU. The container saw only that
GPU's render node: `device.count` was 1, and the PCI bus id matched the lease.

- **vLLM's own backend table for A:** `linear | 170 | TritonFp8BlockScaledMMKernel |
  …linear_attn.{in_proj_qkvz,out_proj}, …mlp.shared_expert.{gate_up_proj,down_proj}, …self_attn.{qkv_proj,o_proj},
  …indexer…`. That is 30×2 + 40×2 + 10×2 + 10 = 170, every merged target module. The official control instead shows
  `475 | unquantized [w=bfloat16]` for the same modules.
- **Per module, read from the loaded model:** `in_proj_qkvz`, `out_proj`, `shared_expert.gate_up_proj`, `down_proj`,
  `qkv_proj`, `o_proj` and `index_qk_proj` are `Fp8LinearMethod`. Their weight dtype is `float8_e4m3fnuz`, so vLLM
  renormalized the checkpoint's `e4m3fn` for gfx942. Each carries a float32 `weight_scale_inv`, for example [96, 16]
  for the merged qkvz. `in_proj_ba`, `conv1d`, the router, `shared_expert_gate`, the HC mixers, `embed_tokens` and
  `lm_head` are unquantized BF16. The PLE table is `Qwen4ExpPLEFp8EmbeddingMethod`. Routed experts are
  `Fp8MoEMethod` on `TritonExperts`.
- **Generations:** four greedy completions with thinking off are coherent in English, code and Traditional Chinese,
  and close to the control's wording. Only lengths and hashes are kept in the data file, per DATA_POLICY.
- **Same result on `vllm/vllm-openai-rocm:qwen4-gfx942`** (local image id `ef02453dcb40`, which has the native
  extensions built in and nothing mounted). A loads with the same 170 `TritonFp8BlockScaledMMKernel` linears, and its
  four greedy completions hash identically to the run on the mounted rebuild. B fails with the same
  `lm_head.weight_scale_inv` error. Rows `trunkA@qwen4-gfx942` and `trunkB@qwen4-gfx942`.
- **With `VLLM_ROCM_USE_AITER=1`**, an earlier run selected `AiterFp8BlockScaledMMKernel` for the same 170 linears
  before it failed for the reason in the first precondition below (**Observed**, a run log that is not kept).

**Preconditions any later run must reproduce:**

1. **The image's vLLM C extensions fail on gfx942.** Both A and the official control died in the profiling run with
   "invalid kernel file", and later with `HSA_STATUS_ERROR_MEMORY_FAULT`, until the baseline harness's gfx942
   rebuild of `_C`, `_C_stable_libtorch`, `_moe_C_stable_libtorch` and `_rocm_C` was mounted over them. This agrees
   with the QSA notes in [`data/README.md`](data/README.md), which say the image's vLLM C++ extensions carry gfx950
   code only. Setting `max_num_batched_tokens` to 2048 and moving the PLE table from pinned host memory to the GPU
   did not help without the rebuild. Later runs should use `vllm/vllm-openai-rocm:qwen4-gfx942`, which has the same
   rebuild built in and gave the same result (above).
2. **Smoke settings:** TP 1, `max_model_len` 8192, `max_num_batched_tokens` 2048, CUDA graphs on, multimodal off,
   `engram_config.cpu_offload=False` (PLE table on GPU), and `VLLM_ROCM_USE_AITER` unset (vLLM's default is off).
   A speed comparison must fix the AITER setting identically for both arms, and should run both settings, because
   the kernel changes from Triton to AITER.

## Open

- **KL against BF16** for A and for the official FP8 at matched positions, through the kl-instrument's `tools/quant_kl`
  vLLM backend. The arm counts only if its mean KL stays near the official FP8's. The rule must be predeclared before
  the run. Mac evidence warns that GDN is sensitive at 4–5 bits (`../qwen4-compression/gdn-bits.md`); 8-bit is
  untested.
- **Speed** with the baseline harness: A against the official FP8, matched in time on the same GPU and image, at batch
  1/8/64, MTP off and on, with AITER off and on.
- **B** needs a runtime change in the fork (`Fp8Config` covering `ParallelLMHead`, or a working online per-channel
  `lm_head` target on a pre-quantized checkpoint). The silent no-op of the `targets` override is worth reporting
  upstream once it has been reproduced on its own.
- **Task scores** (tool calling, GSM8K) come only after KL passes.

## Predeclaration (2026-12-07, written before any grading run)

These are the rules for task #13. They decide release, iterate or drop for trunk A against `Qwen/Qwen4-35B-A3B-FP8`
("official"). They were written before any KL, task or speed number for A existed. Any later edit to this section is
dated and justified underneath it, not made in place.

**Arms.** A is `Qwen4-35B-A3B-FP8-trunkA` and O is the official FP8. Both run on `vllm/vllm-openai-rocm:qwen4-gfx942`,
TP 1, `--trust-remote-code`, `max_model_len` 16384, multimodal off, and BF16 KV. Every run takes one leased GPU, and
the container sees only that GPU (`$GPU_DOCKER_ARGS`, bus id checked inside). Records keep scores, token counts and
hashes, never prompt or completion text.

**Q1 KL (gate).** The tool is `tools/quant_kl`, vLLM backend, against the FP8 reference cache that kl-instrument built
(64 seeded sequences × 512 tokens, 4 categories, k = 64, 32,704 positions). In one session, at the reference's
settings, two arms are scored: A, and a fresh O repeat that measures the floor. *Excess* is KL(A) − KL(O-repeat).

- Pass: excess mean KL on `all` ≤ 0.010 nats, no category's excess > 0.020, and top-1 agreement on `all` within
  1.0 pp of the O repeat.
- Why 0.010: on the same corpus generator, the smallest published-format step graded on the Mac (oQ4e → oQ3.5e) moved
  mean KL against BF16 by 0.046 nats (`../qwen4-mac/data/quality/kl-oq4e.jsonl`, `kl-oq3.5e.jsonl`). oQ4e's whole
  distance from BF16 was 0.031. A trunk change that costs under a quarter of one format step, and a third of a 4-bit
  build's total error, is small enough to sit inside "same format class". 0.010 is also about the size of the FP8
  repeat floor itself (0.0106 on `all`, kl-instrument's `scores.jsonl`, repeat1). An excess under it cannot be told
  apart from run-to-run noise with this instrument, and that is the strongest claim this rule makes.
- KL here is against FP8, not BF16. A result says "A is as close to O as O is to itself". It does not say that A is
  close to BF16.

**Q2 GSM8K (gate).** lm_eval `gsm8k`, 5-shot, all 1,319 questions, greedy, `exact_match` with flexible extract,
served through the OpenAI completions endpoint, the same harness for both arms.

- Pass: A ≥ O − 1.5 pp, and an exact McNemar test on the paired per-question outcomes gives p ≥ 0.05 whenever A < O.
- Why 1.5 pp: at an accuracy near 0.9 the binomial SE of one arm is 0.83 pp. 1.5 pp is about two SE, a margin a real
  regression of that size would exceed, and a noise difference usually would not. The paired test guards the case
  where few discordant questions all go one way.

**Q3 tool calls (gate).** The repo's `evals.run --tasks tools --n 200 --seed 0 --no-thinking`, with the same seeded
200 cases for both arms.

- Pass: A's correct-call rate (right name and arguments) ≥ O − 3 pp, and A's parseable-JSON rate ≥ O − 1 pp.
- Why: n = 200 gives a binomial SE of about 1.5 pp near 0.9. 3 pp is two SE. JSON validity should be near 100% for
  both, so a 1 pp drop means about 2 extra broken calls.

*Clarification of Q3, 2026-12-07, before any Q3 run.* The `tools` task records `score` (name and arguments
right), `name_correct` and `malformed_tool_call` (the server could not turn the reply into a tool call). It has no
separate JSON-validity field. So "parseable-JSON rate" means 1 − mean `malformed_tool_call`, with the same 1 pp margin.

**S1 speed at c=1 (gate).** The client is `vllm bench serve` (random dataset, input 1024, output 256, `--ignore-eos`,
seed fixed per rep), MTP off. Both servers are resident on the same GPU at once (`gpu_memory_utilization` 0.45 each),
and benches alternate between them A B B A A B. That gives three reps per arm, matched in time without reloads.
Concurrency is 1 (32 prompts) and 8 (64 prompts). The whole block runs once with `VLLM_ROCM_USE_AITER` unset and once
with it set to 1, with fresh servers.

- Metric: median TPOT per rep, averaged over the 3 reps.
- Pass: in the AITER setting where O is faster at c=1 (the setting a deployment would use), A's c=1 TPOT ≤ 0.95 × O's.
  The minimum release gain is 5%.
- Why 5%: smaller gains fall inside what kernel tuning and image updates move from week to week (`fmoe-tune.md`). A
  user would not choose a non-official checkpoint for less.

**S2 speed at c=8 (gate).** In the same setting, A's c=8 TPOT ≤ 1.02 × O's: no throughput regression beyond 2%.

**Reported, not gating.** These are reported but do not decide anything:

- the other AITER setting;
- one MTP k=1 cell at c=1, same alternation, in O's faster AITER setting (MTP is unchanged in A, so only the target's
  speed and agreement move);
- TTFT;
- per-category KL.

**Decision.**

- **Release:** Q1, Q2, Q3, S1 and S2 all pass.
- **Iterate:** quality passes (Q1–Q3) but S1 or S2 fails, so the bytes did not turn into time on this kernel path.
  Next step is kernel or launch work, then re-test. Iterate also applies when S1 passes and quality misses one gate by
  less than its own margin (for example excess KL between 0.010 and 0.020); the next step is to keep the failing
  component BF16.
- **Drop:** excess KL > 0.020 on `all`, or GSM8K fails Q2 by more than twice its margin (A < O − 3 pp).

## Grading result (2026-12-07)

Data: `data/raw/fp8-trunk/{speed,tools,gsm8k}.csv`, `grade-summary.json`, and `data/raw/kl/trunkA-vs-official.jsonl`
(kl-instrument), reproduced exactly in a separate session as `data/raw/fp8-trunk/kl-repro.jsonl`. Scripts:
`scripts/grade/`.

| gate | rule | trunk A | official (O) | result |
|---|---|---|---|---|
| Q1 KL vs O, `all` | excess ≤ 0.010; drop if > 0.020 | 0.0242 | 0 (repeat) | **fails, past the drop line** |
| Q1 worst category | excess ≤ 0.020 | 0.0595 (`wikitext`) | 0 | fails |
| Q1 top-1 agreement | within 1.0 pp of O | 89.59% | 100% | fails (−10.4 pp) |
| Q2 GSM8K 5-shot, 1,319 | A ≥ O − 1.5 pp | 0.8415 | 0.8620 | **fails** (−2.05 pp; 81 vs 108 discordant, McNemar p = 0.058) |
| Q3 tool calls, 200 | ≥ O − 3 pp; malformed ≤ O + 1 pp | 0.865, 0 malformed | 0.890, 0 malformed | passes (−2.5 pp; 13 vs 18, p = 0.47) |
| S1 TPOT c=1, AITER on (O's faster setting) | A ≤ 0.95 × O | 5.08 ms | 4.58 ms | **fails** (A/O 1.109) |
| S2 TPOT c=8, AITER on | A ≤ 1.02 × O | 8.30 ms | 8.20 ms | passes (A/O 1.012) |

- **Quality (Measured).** Trunk A drifts from the official model by more than the official model's own
  batch-composition noise. That noise is KL 0.015–0.016 on `all` when the same checkpoint is scored at
  `max_num_seqs` 8 or 64 instead of 1 (`data/raw/kl/fp8-noise-floor.jsonl`), and A is at 0.024. The loss is
  largest on `wikitext` and `prose` and smallest on `code`. GSM8K and the tool set both move down by about 2 pp.
  Taken alone, each of those two is within about two standard errors.
- **Speed (Measured).** The reported cells, which do not gate:
  - AITER off: A/O is 1.205 at c=1 (6.90 vs 5.72 ms) and 1.099 at c=8.
  - MTP k=1 at c=1 with AITER on: A/O is 1.063 (3.63 vs 3.42 ms).
  - Max-min spread of the 3 reps of one arm: up to 0.12% at c=1, up to 2.0% at c=8, and 4–8% in the MTP cell, where
    acceptance varies between reps. So the S2 ratio, 1.012, sits inside the c=8 spread, and S2's pass means "no
    regression detected", not "equal".
  The 25% fewer weight bytes per token (`bytes.csv`) do not show up as decode time on this runtime. Instead, the trunk
  gets slower.
- **Inferred, not isolated:** at M = 1–8 the block-FP8 GEMM path on gfx942 costs more per call than the BF16 GEMM it
  replaces. That path is `TritonFp8BlockScaledMMKernel` with AITER off and `AiterFp8BlockScaledMMKernel` with it
  on, both with a dynamic per-token-group FP8 quantization of the activation. On that reading, the trunk projections
  were not bandwidth-bound enough for the byte saving to dominate. No kernel-level profile was taken.
- **Not established:**
  - that block FP8 is slower than BF16 on gfx942 in general, since only these shapes and this image were measured;
  - which trunk component causes the quality loss (no per-component ablation was run);
  - anything about trunk B (it does not load).

**Deviations from the predeclaration.** Each was made before the affected gate's numbers were read, except where
stated.

1. *Q1 floor.* The predeclaration cited the floor as 0.0106, measured at `max_num_seqs` 256. kl-instrument then
   showed that this floor is batch-composition noise. At `max_num_seqs` 1, a repeat of the official checkpoint
   scores exactly 0. A was scored at `max_num_seqs` 1 against the `max_num_seqs` 1 reference, so its whole KL is
   the excess. The thresholds (0.010 pass, 0.020 drop) were not changed. The batch-composition noise (0.015–0.016)
   is given above as context, and A exceeds it too.
2. *Speed servers.* The servers ran with `max_num_seqs` 32. The predeclared launch failed at
   `gpu_memory_utilization` 0.45: vLLM's default of 1024 sequences exceeds the 95 Mamba cache blocks that fit. A
   first AITER-on block with vLLM's default sequence limit (archived outside the repository, not in `speed.csv`) gave
   the same c=1 ratio, 1.10.
3. *GSM8K serving.* GSM8K ran with one arm served at a time, not both at once. The concurrent attempt hung both
   engines (GFX 100%, no tokens for more than 10 minutes) and produced no scores. The tool set had already finished
   in that session, and its results are kept.
4. *lm_eval* request timeout was raised to 600 s for the serial run.
