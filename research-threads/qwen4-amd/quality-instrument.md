# Quality instrument on MI300X: top-k KL through vLLM, and its noise floor

**Status: instrument built and its floor measured, 2026-12-07.** Labels follow [`EVIDENCE.md`](../../EVIDENCE.md).
Data: [`data/raw/kl/`](data/raw/kl/) and [`data/raw/components/`](data/raw/components/), described in
[`data/README.md`](data/README.md#rawkl-and-rawcomponents).

**The reference here is the FP8 checkpoint, not BF16.** Only `Qwen/Qwen4-35B-A3B-FP8` (revision `4d35041f`) is on
this host. A KL measured against it says how far an arm moves from FP8 serving. It is not comparable to a KL against
BF16 on the Mac side, and an FP8 arm's own quantization error is outside it.

## Result

- Two runs of the same FP8 checkpoint with identical settings (`max_num_seqs` 1) give per-position KL of exactly 0
  and top-1 agreement 1.0 on 32,704 positions (**Measured**, two runs). The engine is deterministic for a fixed
  batch composition.
- Changing one serving setting moves KL by about 0.015 although the weights are identical (**Measured**, one
  corpus, one GPU):

  | run (reference = `max_num_seqs` 1, graphs on) | mean KL | p50 | p99 | top-1 |
  |---|---|---|---|---|
  | repeat of the same settings, twice | 0 | 0 | 0 | 1.000 |
  | `enforce_eager` | 0.01681 | 0.0054 | 0.204 | 0.904 |
  | `max_num_seqs` 8 | 0.01480 | 0.0029 | 0.195 | 0.920 |
  | `max_num_seqs` 64, twice (identical to each other) | 0.01628 | 0.0049 | 0.203 | 0.913 |

  By category (eager / 8 / 64): code 0.0053 / 0.0041 / 0.0043, tool JSON 0.0068 / 0.0062 / 0.0063, prose 0.0144 /
  0.0116 / 0.0129, wikitext 0.0407 / 0.0373 / 0.0416. Perplexity on the same tokens moves 6.934 to 6.912 / 6.911 /
  6.920 (**Measured**).
- **Reading rule for this host (Derived from the table):** an FP8 arm whose mean KL against the FP8 reference is
  below about 0.015 has not been shown to differ from a re-run of the same weights under a different batch or
  graph mode. KL differences between arms smaller than about 0.003 are not resolved by any of the three changed
  settings (their spread is 0.0148 to 0.0168). The floor applies per category in proportion: wikitext is about
  2.5 to 3 times the mean, code about a third.
- **Pin the batch.** `vllm-reference` and `vllm-score` default to `max_num_seqs` 1, so every sequence is its own
  forward pass and the result does not depend on scheduling. This is why the repeat is exactly 0.

## Method

`python -m tools.quant_kl vllm-reference` and `vllm-score` (module `tools/quant_kl/vllm_backend.py`, launcher
`tools/quant_kl/run_vllm_docker.sh`). The corpus is the existing one (`corpus.py`: seeded code, tool JSON and prose,
plus a wikitext-2 test slice fetched at run time; 64 sequences of 512 tokens, 16 per category, tokenized by the
checkpoint's tokenizer). The numpy KL math in `kl.py` is unchanged.

- **Reference.** `prompt_logprobs=64` on a one-token generation. vLLM returns log-softmax values over the full
  vocabulary, so the stored normalizer is 0 and the tail mass is `1 - sum(exp(top-64))`, which `kl.tail_logmass`
  already computes. The actual next token is added to the dict by vLLM even when it ranks below 64, so entries are
  filtered to ranks 1 to 64 and checked to be exactly that set.
- **Candidate.** `prompt_logprob_token_ids` set to the reference's 64 ids per position: the candidate's log-prob at
  exactly those ids, read back from `RequestOutput.prompt_token_id_logprobs` (an array, one row per scored
  position). `prompt_logprobs=1` in the same request supplies the candidate's own argmax and the target token's
  log-prob for perplexity. Nothing is approximated by taking a top-n of the candidate, which is what the first
  plan assumed would be needed.
- The reference arrays are token ids and log-probs only. No text is stored.
- Parsing and format conversion are unit-tested without a GPU in `tests/test_quant_kl_vllm.py`
  (`uv run --extra dev pytest -q tests/test_quant_kl_vllm.py`, 7 tests). Those tests are not a measurement; the run
  above is.

## Approximation and what the instrument cannot measure

- **KL_k is a lower bound** on the full KL (data-processing inequality, as in `kl.py`): divergence inside the tail
  beyond 64 ids is folded into one bucket. Mean tail mass of the FP8 reference on this corpus is about 0.03 and up
  to 0.76 at a position (**Observed**, from the reference file).
- **Not BF16.** FP8 weight error, FP8 activation quantization and anything the checkpoint's authors did are in the
  reference and cancel. An arm that made FP8 worse relative to BF16 would show up only through its distance from
  FP8, in either direction.
- **The floor is not a noise estimate of an arm.** The six runs change serving settings of one checkpoint. They show
  that FP8 serving numerics are sensitive to batch composition and graph mode at the 0.015 level. They do not
  show how much KL a change of weights with identical kernels adds on its own; no run here changed weights
  (**Not established**).
- **Why batching matters is Inferred, not isolated.** In a 64-sequence call, sequences 1 to 3 differ from the same
  prompt run alone in every one of 511 rows (> 0.01 in log-prob), while sequence 0, first in the batch, is
  identical (**Observed**, one session, `batch-dependence-diag.txt`). That fits a quantity computed across the
  batch, such as a dynamic activation scale, or a batch-shape-dependent kernel choice. Neither was checked.
- At `max_num_seqs` 256 with all 64 prompts submitted at once, a diagnostic session saw two identical calls
  disagree in one run and agree exactly in later ones, which fits scheduling that depends on request arrival
  timing. That session ran before the GPU assignment below was fixed and is discarded; the pinned
  `max_num_seqs` 1 default exists so the instrument does not depend on it.
- **Serving-batch quality is not what the max_num_seqs 1 score reports.** An arm scored alone may rank differently
  under production batching. The 8 and 64 rows are the only evidence on that, and only for the FP8 checkpoint.
- One corpus, seed 0, 64 sequences, one GPU. Sequences are 512 tokens, so long-context behaviour (QSA sparse
  selection engages on long sequences) is not exercised.
- Synthetic categories are generated, wikitext is fetched and not stored; neither is real agent traffic.

## Where the batch dependence starts, and trunkA

- **Observed (one session, [`batch-threshold-diag.txt`](data/raw/kl/batch-threshold-diag.txt)):** sequence 1 submitted in
  calls of 2 and 4 sequences reproduces its alone result (0 of 511 rows differ by more than 0.01). In calls of 8 and
  16 sequences it does not (all rows differ), and the two large calls differ from each other. Within an 8-sequence
  call, sequence 0 equals its alone result and sequences 1 to 7 do not; submitting the same 8 in reverse order,
  sequences 1 to 6 give the same values as before and the first and last swap roles. The same prompt twice in one
  call gives identical rows. Repeating the call gives identical values.
- **Inferred, not isolated:** the numerics change once the tokens scheduled in one step pass a threshold somewhere
  between about 1,500 and 3,500 (the scheduler's step composition was not logged), as a token-count-dependent
  kernel choice would do (fused-MoE tile config, GDN or sparse-attention prefill kernel). No run separated the
  MoE path from GDN/QSA. The first `VLLM_ROCM_USE_AITER=1` attempt failed
  at engine start for a reason of my own: the diagnostic script had no `if __name__ == "__main__"` guard, and importing
  AITER makes vLLM start its engine with `spawn` ("An attempt has been made to start a new process before the current
  process has finished its bootstrapping phase"). With the guard it starts (see below).
- **trunkA against the official FP8** (`max_num_seqs` 1, graphs on, the settings of the zero-floor repeats; Measured):
  mean KL 0.0242, p99 0.312, top-1 0.896 (code 0.0074, tool JSON 0.0112, prose 0.0190, wikitext 0.0595). The official
  checkpoint scored again in the same session gives exactly 0. The excess is therefore not run noise, but it is the
  same size as the 0.015 to 0.017 that unchanged weights show when only the serving setting changes, so this one
  number does not show that trunkA is worse than a numerically perturbed official. Which of the two it is was not
  tested (**Not established**).

## Where the batch dependence enters (eager hooks)

Forward hooks on 839 modules, official FP8, `enforce_eager`, one sequence alone against the same sequence inside
2-, 8- and 16-sequence calls ([`layer-divergence-eager.txt`](data/raw/kl/layer-divergence-eager.txt), Observed, one
session):

- Outputs already differ in layer 0, at about 1e-8 relative (abs-sum), from the first ops after the embedding. In the
  8- and 16-sequence calls the first module whose output differs is a hyper-connection input-mix projection
  (`attn_hyper_connection.input_mix_weight_*`), a small BF16 GEMM, ahead of the GDN and MoE modules. In the
  2-sequence call it is the GDN path (`linear_attn`) first. The difference at the end of a layer grows from about
  1e-7 (layer 0) to 1e-5 (layer 1), 1e-4 (layer 10) and 1e-3 (layer 39).
- So the dependence is not a single MoE or attention kernel: bits change from the first GEMMs on, and FP8
  rounding then amplifies them (**Inferred**; the amplification was not isolated from other causes).
- vLLM's Triton fused-MoE default config, read in `vllm/model_executor/layers/fused_moe/fused_moe.py`,
  `get_default_config` (line 1485 in this image): for `fp8_w8a8` with block shape only `BLOCK_SIZE_M` (16 / 32 / 64 /
  128 at M <= 32 / 96 / 512 / above) and `num_warps` (4 at M <= 128, else 8) depend on M, and `block_k` and
  `block_n` are fixed for M > 64. A change of M tile does not alter the K-reduction order, so this config does not
  explain a difference between 512 and 4,096 tokens (**Derived from reading the code, not tested**).
- `VLLM_BATCH_INVARIANT=1` is the upstream switch for this. On this image it aborts at engine start with
  "batch_invariant mode is not supported for GDN_ATTN" (**Observed**), so that comparison could not be made.
- Not done: graph mode cannot be hooked this way, and the eager run does not reproduce the graph-mode threshold
  (in eager the 2-sequence call already differs at 1e-7, while in graph mode its KL against alone was exactly 0).
  Eager and graph numerics differ, so the eager hook trace explains where bits can change, not the measured
  threshold.

## Component sensitivity sweep (fake quantization, transformers reference)

Method: `tools/quant_kl/hf_sweep.py`, `fakequant.py`. transformers 5.26.0 (its own `qwen4_moe`, torch GDN fallback, no vLLM
kernels) loads the FP8 checkpoint dequantized to BF16; that model is the reference and every arm is compared with it
over the whole vocabulary (exact KL). One component per arm is fake-quantized in place, everything else identical.
Sanity check: this BF16-dequantized model against the vLLM FP8 reference gives KL 0.0159 and top-1 0.912 on the same
tokens (Measured), the same size as the vLLM serving-setting floor, so the two implementations agree to within the
numerics noise. Data: [`data/raw/sensitivity/`](data/raw/sensitivity/).

| arm | KL (all) | top-1 | note |
|---|---|---|---|
| identity | 0 | 1.000 | determinism |
| lm_head per-channel FP8 / block-FP8 | 0.0019 / 0.0021 | 0.950 / 0.953 | below the control level |
| noise 2^-9 on q/k/v/o + indexer / experts / GDN | 0.0140 / 0.0153 / 0.0159 | 0.923 / 0.922 / 0.919 | **control**, about a BF16 half-ulp |
| QSA q/k/v/o + indexer, chan / block FP8 | 0.0167 / 0.0169 | 0.913 / 0.915 | within 0.003 of its control |
| PLE table, FP8 per row | 0.0171 | 0.918 | near-identity requantization |
| shared expert, block / chan FP8 | 0.0173 / 0.0174 | 0.912 | at the control level |
| HC input-mix, block FP8 | 0.0187 | 0.913 | |
| GDN projections, chan / block FP8 | 0.0198 / 0.0204 | 0.908 / 0.906 | about 0.004 above control |
| PLE table INT4 g32 | 0.0203 | 0.907 | about 0.004 above control |
| trunkA set (GDN + QSA + shared), block / chan | 0.0218 / 0.0222 | 0.908 / 0.904 | real trunkA in vLLM against FP8: 0.0242 |
| trunkB (trunkA + lm_head block) | 0.0233 | 0.901 | |
| routed experts INT4 g32 RTN | 0.0336 | 0.891 | about 0.018 above control |
| routed experts MXFP4 (emulated) | 0.0488 | 0.868 | about 0.033 above control |

- **The resolution limit is the control, not zero (Measured).** A relative perturbation of 2^-9 on the weights of any one
  trunk component moves KL to 0.014 to 0.016 and top-1 to 0.92, however small the perturbation is in weight space.
  Perturbations small enough to vanish in BF16 (2^-12, 2^-16) give exactly 0. The perturbed model is a different
  rounding of the same function, and the output distribution at these positions moves as much as the FP8 trunk arms do.
  Whether the amplification is chaotic dependence through the layers or discrete choices flipping (router top-8,
  QSA block selection) was not separated (**Inferred**, not tested).
- **What the sweep resolves (Derived from the table against the control range 0.0140 to 0.0159):** the routed
  experts at 4 bits are clearly worse (INT4 g32 +0.018, MXFP4 +0.033 over control; wikitext 0.084 and 0.128). GDN
  and PLE-INT4 are about 0.004 above control, the trunkA set about 0.006. QSA FP8, the shared expert and the PLE
  FP8 requantization are not distinguishable from perturbation. The `lm_head` is the only component below the
  floor, because a perturbation after the last layer does not pass through the trunk.
- **Block against per-channel FP8 is not resolved (Measured, differences 0.0001 to 0.0007).** Per-channel is
  not worse than block-FP8 on any trunk component here; with the control at 0.014 to 0.016 the data cannot rank them.
- **Not established:** additivity (the trunkA set, 0.0218, is about the control plus the GDN excess, not the sum of
  the three arms' KL), the effect on task scores or on long context (512-token sequences only), and anything about a
  built checkpoint: these are weight-space fake quantization with torch RTN, not what a vendor kernel computes. Experts
  and PLE start from FP8-rounded values, so INT4 and MXFP4 are requantizations of FP8, not of BF16 master weights.

## Mechanism: hipBLASLt picks a different kernel per M (F15)

- **Observed ([`gemm-m-dependence.txt`](data/raw/kl/gemm-m-dependence.txt)):** `torch.nn.functional.linear` in BF16 on
  Qwen4's layer shapes, random data, one MI300X. The first 512 rows of an M-row product are compared with the M=512
  product. They are bitwise equal at some M and not at others: for the 2048x4096 `out_proj` shape M=1024 and
  4096 differ in 252 and 269 of 512 rows (max abs difference 0.0156), M=2048 equals M=512; for the 256x8192
  `hc_down` shape M=512 and 1024 are equal and M=2048 and 4096 differ in 34 rows; for the 8192x256 `hc_up` shape M up
  to 4096 is equal and M=8192 differs. Small M (1 to 256) differs for most shapes. The 4x8192 `block_inject` shape
  is equal up to M=4096.
- `torch.profiler` shows the library kernel changing with M, e.g. `out_proj` M=512 `Cijk_..._MT64x64x128_...`, M=1024
  `..._MT128x64x128_...`, M=2048 `..._MT128x112x128_...`, M=4096 `..._MT192x160x64_...`; `hc_down` M=512
  `MT32x48x256`, M=2048 `MT64x64x128`. Equal results occur between some kernels (same reduction depth), not between
  others, which fits a different order of accumulation along K (**Inferred**; the kernels' internals were not read).
- Differing rows are scattered, not a block, and row 0 is among them for `out_proj` M=1024. This does not by itself
  explain "sequence 0 is identical in an 8-call"; in the vLLM graph-mode runs sequence 0 is the one sequence that
  equals its alone result, which the GEMM test does not reproduce (**Not established**; one possibility is that the
  first request is scheduled alone, not checked).
- This is a property of the BF16 GEMM library, not of the MoE tile config read above. The 1e-8 differences in layer 0
  are what the hook trace saw; FP8 rounding downstream turns them into KL 0.015 (**Inferred**).
- **AITER MoE backend (`VLLM_ROCM_USE_AITER=1`, `AiterFp8BlockExperts` in the backend table), 8 sequences as one call
  against alone ([`aiter1-batch-diag.txt`](data/raw/kl/aiter1-batch-diag.txt), Observed, one session):** every
  sequence including sequence 0 differs from its alone result in all rows, per-sequence KL 0.0035 to 0.0106, and
  repeating the same 8-sequence call does **not** reproduce itself (the Triton MoE backend does). That is a
  second, separate non-determinism on gfx942 that the default backend does not show.

## GPU handling note

`gpu-lease` exports `HIP_VISIBLE_DEVICES` as the lease (amd-smi) index, which is not the HIP order on this host.
A container given all of `/dev/dri` plus that variable can run on another agent's GPU (observed: an
out-of-memory against a GPU the lease listed as free). The launcher passes only `GPU_DOCKER_ARGS`, the device
nodes of the leased GPU, and sets no `HIP_VISIBLE_DEVICES`. All numbers above are from runs launched that way; the
earlier runs were discarded.

## Component bytes of the FP8 checkpoint

Stored bytes are **Observed** from the 33 safetensors headers (`python -m tools.quant_kl.components`, built on
`tools/optkit/adapter.py`; every one of 64,361 tensors is classified, none falls in "other"). Decode bytes per token
are **Derived**: batch 1, MTP off, routed experts read at 8/256, every trunk weight read once per token, `embed` one
BF16 row, `mtp` and `vision` not read. **Inferred, not established:** that decode time follows these bytes.

| component | stored GB | share of stored | decode MB / token | note |
|---|---|---|---|---|
| routed experts | 32.220 | 53.6% | 1006.9 | FP8 block, scales included |
| PLE (n-gram embedding tables) | 20.523 | 34.1% | not derived | row gather; size per token depends on the n-gram layout |
| GDN | 2.023 | 3.4% | 2023.1 | BF16 |
| `lm_head` | 1.017 | 1.7% | 1017.1 | BF16 |
| embedding | 1.017 | 1.7% | 0.004 | BF16 row gather |
| MTP head | 0.912 | 1.5% | 0 | not read with MTP off |
| vision | 0.893 | 1.5% | 0 | not read for text |
| hyper-connections (HC) | 0.686 | 1.1% | 686.1 | BF16 |
| attention (QSA incl. indexer) | 0.571 | 1.0% | 571.5 | BF16 |
| shared expert | 0.252 | 0.4% | 251.8 | BF16 |
| router | 0.042 | 0.1% | 41.9 | BF16 |
| total | 60.157 | | 5598.4 (PLE excluded) | |

In this FP8 checkpoint only the routed experts (and PLE tables) are FP8; the trunk is BF16, so about 4.59 GB of
the 5.60 GB read per token is BF16 trunk and 1.01 GB is FP8 experts (**Derived**). The FP8-trunk arm's own per-token
figure is 5.640 GB ([`data/raw/fp8-trunk/bytes.csv`](data/raw/fp8-trunk/bytes.csv)); the 0.04 GB difference is not
traced here and is probably a gather or embed accounting choice.
