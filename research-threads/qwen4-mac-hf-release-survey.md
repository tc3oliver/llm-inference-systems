# Research thread — Qwen4-35B-A3B MLX release survey (Hugging Face market and quantization methods)

**Status: desk survey, 2026-12-04. Nothing on this page was measured here.**
Every number is either read from a published artifact (labelled **Observed**:
the Hugging Face API, a `config.json`, a safetensors header, or source code at a
named revision), arithmetic over those numbers (**Derived**), a mechanism the
numbers are consistent with (**Inferred**), or a third party's own claim
(**Reported**, which is a statement about their artifact, not evidence about
ours). It feeds the Mac track of
[Qwen4 inference optimization](qwen4-inference-optimization.md) and the
first-release decision; it does not establish the quality, speed or memory of
any configuration.

Hub repositories were changing revision within hours of each other on the
survey date. The revisions read are listed in [Sources](#sources); re-read
before quoting any row.

## Model facts that drive the size arithmetic

From the official BF16 checkpoint's safetensors headers (revision `849378c8db0d`,
113.65 GB, 56.823B stored parameters) and `config.json` (`model_type`
`qwen4_moe`, text `qwen4_moe_text`). **Observed.**

| Component | Logical params | Share | Notes |
|---|---:|---:|---|
| Routed experts (256 per layer, top-8, 40 layers) | 32.212B | 56.7% | gate/up 2/3, down 1/3 of the bytes |
| PLE n-gram tables | 20.480B | 36.0% | one PLE layer (index 1, "layer 2" on the card); 16 heads × ~10.0M rows × 128 dims; stored as 16 or 128 shards depending on converter |
| GDN linear attention (30 layers) | 1.012B | 1.8% | |
| MTP head (1 layer) | 0.859B | 1.5% | |
| `embed_tokens`, `lm_head` (untied) | 0.509B each | 0.9% each | vocab 248,320 |
| Vision tower | 0.447B | 0.8% | |
| Hyper-connection mixers | 0.343B | 0.6% | |
| QSA attention q/k/v/o (10 layers) + indexer | 0.273B + 0.013B | 0.5% | |
| Shared expert, router, PLE projections | 0.126B, 0.021B, 0.021B | 0.3% | |

Two consequences shape everything below. **Derived:** the n-gram tables are
36% of the parameters but are read only as row gathers (16 rows of 128 values
per token), so their precision moves disk size and, if resident, memory, while
the routed experts set most of the resident footprint once the tables are on
SSD. The decoder trunk outside the experts is only 2.83B parameters, so
protecting it at 8 bits costs about 1.3 GB over 4-bit.

KV state is small. **Derived** from `config.json`, assuming a BF16 cache: 10
full-attention layers × 2 KV heads × 256 dims × K and V ≈ 20.5 KB per token,
plus about 0.6 KB per token of compressed indexer keys — about 0.69 GB at 32K
tokens, 2.77 GB at 128K, 22.1 GB at 1M. The 30 GDN layers add a fixed ~63 MB
recurrent state. Whether a given runtime stores the cache in BF16 or
quantizes it is **not established** here.

## What is published (MLX)

Per-component bytes come from the safetensors headers of each repository
(range reads, no download). **Observed.** Bits per weight (bpw) include group
scales and biases. "–" means the component is absent.

| Repository | Total | Routed experts | n-gram tables | Trunk (attn/GDN/HC/embed/head) | MTP | Vision | Loader |
|---|---:|---|---|---|---|---|---|
| `mlx-community/…-3bit` | 25.22 GB | 3b g64 (3.5) | 3b g64 (3.5), 8.96 GB | 3b g64, router BF16 | – | BF16 | mlx-lm PR (draft) |
| `mlx-community/…-3bit-text` | 24.35 GB | 3b g64 | 3b g64 | 3b g64 | – | – | same |
| `mlx-community/…-4bit` | 32.15 GB | 4b g64 (4.5) | 4b g64 (4.5), 11.52 GB | 4b g64 | – | BF16 | same |
| `mlx-community/…-4bit-text` | 31.26 GB | 4b g64 | 4b g64 | 4b g64 | – | – | same |
| `mlx-community/…-6bit` / `-6bit-text` | 46.03 / 45.16 GB | 6b g64 (6.5) | 6b g64, 16.64 GB | 6b g64 | – | BF16 / – | same |
| `mlx-community/…-oQ3e-mtp` | 30.86 GB | 3b g64 (3.5) | **4b g32 (5.0)**, 12.80 GB | 5–8b mixed (GDN 7.5, attn 6.4, embed 8.5, head 6.5) | 4b (4.5) | BF16 | oMLX; needs trust-remote-code tokenizer |
| `mlx-community/…-oQ4e-mtp` | 35.22 GB | 4b g64 (4.5) | 4b g32 (5.0), 12.80 GB | 8b (head 6b) | 4b/8b (4.75) | BF16 | same |
| `mlx-community/…-oQ6e-mtp` | 48.72 GB | 6b g64 (6.5) | 6b g32 (7.0), 17.92 GB | 8b | 6b (6.6) | BF16 | same |
| `unsloth/…-MLX-4bit` | 34.03 GB | 4b/5b g64 (4.83; 1/3 at 5b) | 4b g64, 11.52 GB | 8b | – | – | mlx-lm + Unsloth patch |
| `nace-ai/…-MLX-4bit` | 34.20 GB | 4b g64 | 4b g32, 12.80 GB | 4b, embed/router/indexer 8b | 4b/8b | BF16 | Kapitsa (unreleased version) |
| `Shiftedx/…-MLX-4bit` | 32.16 GB | 4b g64 | 4b g64 (128 shards) | 4b, router 8b | – | BF16 | mlx-vlm |
| `Shiftedx/…-MLX-Quality` | 33.36 GB | 4b g64 | 4b g64 | 4b with 142 modules at 8b (per card) | – | BF16 | mlx-vlm + patch |
| `cguldogan/…-8bit`, `ddalcu/…-MLX-Serve-8bit` | 59.9 GB | 8b g64 (8.5) | 8b g64, 21.76 GB | 8b | – | BF16 | mlx-vlm / mlx-serve |
| `OsaurusAI/…-JANG_4M` | 36.81 GB | 4b g64 (GPTQ-style per card) | 4b g32, 12.80 GB | 8b, hyper-connections BF16 | 4b (4.9) | BF16 | Osaurus ≥ 1.0.17 only; ships a 0.7 GB BF16 DFlash2 drafter |
| `OsaurusAI/…-JANGHT3.0` | 27.59 GB | **2.21 bpw**, Hadamard-32/128 trellis + codebook | 4b g32, 12.80 GB, SSD `pread` | 8b, hyper-connections BF16 | 4b | BF16 | Osaurus only; same drafter |

Also present but not MLX: Unsloth GGUF ships the n-gram table as a separate,
swappable file — IQ4_NL 11.52 GB, Q5_1 15.36 GB, Q8_0 21.76 GB, BF16 40.96 GB —
next to trunks from 11.9 GB (UD-IQ2_XXS) to 24.7 GB (UD-Q4_K_XL); llama.cpp
loads it with `--ple` and reads it lazily from disk. **Observed.** NVFP4,
W4A16 and FP8 checkpoints for CUDA runtimes exist and are out of scope.

What the table says, component by component. **Observed** unless labelled.

- **n-gram tables are never below 3.5 bpw in MLX.** Uniform converters put them
  at the base bit width with group 64; oQ, nace-ai and both JANG builds use 4-bit
  group 32 regardless of level. oMLX's quantizer enforces this
  (`_OFFLOAD_TABLE_MIN_BITS = 4`, tables priced outside the level's bit budget).
  No one publishes a 2- or 3-bit group-32 table, or ships the table as a
  separately swappable MLX artifact as the GGUF release does.
- **MTP is kept only by oQ, nace-ai and JANG.** Every uniform conversion,
  including both 8-bit ones and the Unsloth MLX build, drops it.
- **Vision is kept at BF16 by everyone who keeps it** (0.89 GB); no release
  quantizes it, and oQ excludes it from its bit budget.
- **No published quality numbers** accompany any `mlx-community` Qwen4 release.
  Only the JANG cards report fidelity against BF16 (**Reported**: JANGHT3.0 mean
  KL 0.184, top-1 agreement 87.6%; JANG_4M mean KL 0.056, top-1 93.8%, on their
  own 90,600-position held-out set). Shiftedx publishes a small pass/fail bench.
- **No Qwen4 oQh build exists**, although oMLX upstream lists `qwen4_moe` as an
  oQh target (routed experts only) — see [Methods](#quantization-methods-usable-with-mlx-today).
- **No MLX release sits between 2.2 and 3.5 bpw of routed experts.** JANGHT3.0 is
  alone below 3.5 and loads only in Osaurus.

## Memory tiers

**The GPU budget.** Metal exposes `recommendedMaxWorkingSetSize`; MLX reads it
as `max_recommended_working_set_size`, wires memory up to the system limit, and
documents raising that limit with `sysctl iogpu.wired_limit_mb` (MLX
`set_wired_limit` docstring; mlx-lm README). Apple does not document the
default fraction. Community reports put it near 75% of RAM (Apple developer
forum thread 732035; a 16 GB machine reporting 12,124 MiB, ≈74%). **Observed**
on one 64 GiB Apple Silicon machine with the limit at its default:
51.84 GiB, ≈81%. So the fraction is not a constant, and the 2/3 figure often
quoted for small machines was not confirmed by any source found. The tier
table below uses 75%, a conservative reading. MLX's allocator itself lets
allocations grow to `min(1.5 × recommended, 0.95 × RAM)` before failing
(`allocator.cpp`), so exceeding the budget degrades into unwired memory and
paging rather than an immediate error. **Inferred** consequence: "fits" means
"fits wired", not "loads".

**PLE SSD offload changes the requirement.** oMLX upstream
(`mlx_vlm_qwen4_exp_compat`, revision `46a31ded`) memory-maps the safetensors
shard holding the n-gram table and gathers only the rows a token selects, with
a 48-thread `pread` prefetch pool for larger gathers. The table is not loaded
as an MLX parameter. Its admission estimate is `1.05 × (checkpoint − table
bytes)`. It forces the SSD mode when the resident load would not fit and mmap
would, and logs that decode "will be roughly 2.5x slower than a resident load"
(the model recommender encodes the same factor as 0.4). That factor carries no
measurement or citation in source; treat it as **Reported**. The reader accepts
affine tables at 2/3/4/5/6/8 bits and group 32/64/128. mlx-vlm upstream has an
opt-in equivalent (`ple_storage.py`, `QuantizedMMapNGramEmbedding`) that needs
a manifest and accepts only group-32 affine (1–8 bits) or NVFP4 tables.
**Inferred:** the uniform `mlx-community` releases, with group-64 tables, can
offload in oMLX but not through mlx-vlm's external store. Page-cache pages
backing an offloaded table are unwired and evictable, so they compete with the
OS rather than with the Metal budget. A cold row read costs a whole 16 KB page
for an 80-byte row, so lowering table bits saves disk and page cache but not
cold reads per token.

**Fit by tier.** **Derived:** weights × 1.05 + 0.5 GiB runtime allowance (the
oMLX recommender's constant) + KV at the stated context must be ≤ 75% of RAM.
The value is the smallest Mac RAM tier that passes.

| Repository | Resident weights (table in RAM) | Tier @32K / @128K | Resident with table on SSD | Tier @32K / @128K |
|---|---:|---|---:|---|
| `mlx-community` 3bit | 26.5 GB | 36 / 48 | 17.1 GB | 24 / 32 |
| `mlx-community` 3bit-text | 25.5 GB | 36 / 36 | 16.1 GB | 24 / 32 |
| `mlx-community` 4bit | 33.8 GB | 48 / 48 | 21.7 GB | 32 / 32 |
| oQ3e-mtp | 32.4 GB | 48 / 48 | 19.0 GB | 32 / 32 |
| oQ4e-mtp | 37.0 GB | 48 / 64 | 23.5 GB | 32 / 36 |
| Unsloth MLX-4bit / nace-ai 4bit | 35.7–35.9 GB | 48 / 64 | 22.5–23.6 GB | 32 / 36 |
| `mlx-community` 6bit | 48.3 GB | 64 / 96 | 30.9 GB | 48 / 48 |
| oQ6e-mtp | 51.2 GB | 96 / 96 | 32.3 GB | 48 / 48 |
| 8-bit | 62.9 GB | 96 / 96 | 40.0 GB | 64 / 64 |
| JANG_4M | 38.0 GB | 64 / 64 | 24.6 GB | 36 / 36 |
| JANGHT3.0 (incl. drafter) | 28.3 GB | 48 / 48 | 14.9 GB | 24 / 24 |

75% budgets used: 16 → 12.9 GB, 24 → 19.3, 32 → 25.8, 36 → 29.0, 48 → 38.7,
64 → 51.5, 96 → 77.3, 128 → 103.1. **Derived.**

Reading the table: nothing fits a 16 GB Mac by this rule, including JANGHT3.0,
whose card recommends 16 GB (**Reported**). Its 12.72 GiB resident claim is
13.66 GB before KV and runtime. On 24 GB, only `mlx-community` 3bit with the
oMLX offload and JANGHT3.0 (Osaurus) fit at 32K. The first has 3-bit trunk,
router-only protection and no MTP. In the standard affine format, no release
with a protected trunk and MTP fits 24 GB. 96 and 128 GB machines are served by
every release, including 8-bit with the table resident.

## Quantization methods usable with MLX today

| Method | Where | Applies to Qwen4 today? | Format / loader | Notes |
|---|---|---|---|---|
| Uniform affine, group 32/64/128, 2–8 bits | MLX core, mlx-lm/mlx-vlm `convert` | Yes, through mlx-vlm (`qwen4_moe` merged 2026-12-04, `bb224121`) | Standard | The baseline of every uniform release above |
| `mixed_2_6` / `3_4` / `3_6` / `4_6` recipes | mlx-lm `convert --quant-predicate` | **Not established**: mlx-lm `main` (`3c5fda5`, 2026-12-01) has no `qwen4_moe` mapping; support is in draft PRs #2140/#2141 | Standard | Q4_K_M-style: more bits on `v_proj`, `down_proj` in first/last eighth and every third layer, and `lm_head` |
| mxfp4 (g32, e8m0, 4.25 bpw), nvfp4 (g16, e4m3, 4.5 bpw), mxfp8 (g32, 8.25 bpw) | MLX `quantize(mode=…)`, `convert --q-mode` | Format yes; no Qwen4 MLX release uses it | Standard MLX; on Apple Silicon run weight-only (mlx-vlm docs) | mlx-vlm's external PLE store accepts NVFP4 tables. oMLX's PLE reader is affine-only (**Observed** in source) |
| Dynamic quant (sensitivity → 4/5-bit mix) | `mlx_lm.dynamic_quant` | Not until mlx-lm loads `qwen4_moe` | Standard | Docs: target bpw range [4.5, 5.5] with defaults |
| DWQ (distil scales/biases from a teacher) | `mlx_lm.dwq` | Same | Standard | Docs: best at 2–4 bits; group 32 helps; teacher can be 8-bit. The 56B stored parameters make teacher memory the constraint (**Inferred**) |
| AWQ | `mlx_lm.awq` | No: `AWQ_MODEL_CONFIGS` lists llama/mistral/qwen2/qwen3/gemma3/deepseek_v2 only | Standard | |
| GPTQ | `mlx_lm.gptq` | Same loader gap | Standard | JANG_4M is the published GPTQ-style Qwen4 build (Osaurus) |
| oQ / oQe (sensitivity bit plan + imatrix rounding + LSQ refit + flip refinement) | oMLX | **Yes**, the published oQ3e/4e/6e builds. Qwen4 calibrates one layer at a time | Standard affine MLX; oMLX docs say mlx-lm/mlx-vlm load it | Levels oQ2/2.5/2.7/3/3.5/4/5/6/8. Experts stay at base bits except oQ3.5 (down +1) and oQ2.5/2.7 (whole layers to 3-bit). Router BF16, embed/head 8b when budget allows, vision untouched, MTP kept at ≥4b with "Preserve MTP". Tables at max(base, 4) bits, g32, outside the budget |
| oQh (signed Walsh–Hadamard input rotation, integer codes) | oMLX | **Listed as target** for `qwen4_moe`/`qwen4_exp`, routed experts only (`oqh/targets.py`, `QWEN4_EXP` scheme). Below oQ4: one scale per row. oQ4 and up: g128 affine on rotated weights. Not in the oQh docs' model list, and no Qwen4 build seen | **oMLX only**; mlx-lm/mlx-vlm cannot load it | **Reported** by oMLX docs: same size as oQe with lower KL, e.g. Qwen3.6-35B-A3B oQ3.5 KL 0.034 → 0.023 (−32%), Qwen3.5-9B oQ2.5 −54% |
| Hadamard rotation primitives (QuaRot/SpinQuant family) | MLX `hadamard_transform` op | No MLX QuaRot/SpinQuant port found. oQh (oMLX) and JANGHT (Osaurus) are the two shipping rotated formats for Qwen4 | Runtime-specific | |
| OptiQ (`mlx-optiq`): KL-sensitivity per layer + knapsack to a target bpw | PyPI, MIT | Qwen4 support **not established** | Standard; loads in stock mlx-lm per its docs | **Reported** gains are the project's own numbers on small dense models |

Recent work that bears on this model's two unusual components:

- **n-gram / Engram tables at low precision.** Chung & Du, *Low-Bit N-Gram
  Embeddings for Language Models* (arXiv 2610.31646): 4-bit tables keep >99% of
  the tables' validation-loss gain in from-scratch models. On Qwen3.8-Flash-Next
  and DeepSeek-V4.1-Flash, low-bit tables save 47–55% of table memory with <1.2%
  perplexity increase. Fewer bits cost more; short fine-tuning recovers part of
  the loss. *N-Gram Memories at Two Bits* (arXiv 2610.21810) reconstructs
  requested rows from a 2-bit code plus a shared Gaussian-trellis program, with
  41–63% lower output KL than 2-bit round-to-nearest. TF-Engram (arXiv
  2607.07388) stores tables across GPU–DRAM–SSD with predictive prefetch. The
  Engram paper (arXiv 2601.07372) reports <3% overhead offloading a 100B table
  to host memory. All **Reported**; none on Qwen4-35B-A3B specifically.
- **Expert-wise bit allocation for MoE.** GEMQ (arXiv 2605.23078: global LP over
  expert importance + router fine-tuning), BitsMoE (2606.00079: shared-basis
  spectral decomposition, bits per spectral unit; reports Qwen3-30B-A3B at
  2-bit), AlphaQ (2606.04980: calibration-free, heavy-tailed spectral
  statistics), and MODE (2606.17118: modality-decomposed routing frequency for
  multimodal MoE). MODE is directly relevant because Qwen4-35B-A3B is a vision
  MoE and oQ's calibration set is text only. None of these ships an MLX
  implementation (**Observed** absence in what was searched). The nearest MLX
  practice is oQ2.5/2.7's whole-layer expert boosts, which are per layer, not per
  expert.
- **MACaQ** (arXiv 2611.10649), block-Hadamard + Flip-Refinement for MXFP4 W4A4,
  is the source of oQe's rounding-refinement step.

## Recent developments (2026-12-01 to 2026-12-04)

Qwen4-35B-A3B was published 2026-12-03 (UTC). All items are from GitHub and
Hugging Face as of about 06:20 UTC 2026-12-04. Third-party numbers are
**Reported**, unverified, and not comparable with each other: hardware,
revision and settings all differ.

**Runtime support landed within hours, and is still moving.**

- oMLX [#5921](https://github.com/jundot/omlx/pull/5921) "Add qwen4_moe support",
  merged 02:08 UTC 2026-12-04 (`e3d241c7`). It routes `qwen4_moe` through the
  vendored `qwen4_exp` runtime for loading, PLE offload, Lightning MTP, oQ,
  memory estimates and the UI, and loads mlx-lm-converted checkpoints with or
  without vision. Issue [#5922](https://github.com/jundot/omlx/issues/5922):
  oQ calibration of Qwen4 ignored the per-model Trust Remote Code setting, so oQ
  builds of Qwen4 failed. Fixed on main in `46a31ded`, the revision read above.
  **Inferred:** any oQ build of Qwen4 needs oMLX at or after `46a31ded`.
- oMLX [#5925](https://github.com/jundot/omlx/pull/5925), open: on oMLX 0.8.5,
  `unsloth/Qwen4-35B-A3B-MLX-4bit` fails to load with a shape error on
  `attn_hyper_connection.block_inject_weight`. That checkpoint sets 8-bit for the
  fused `input_mix_weight_down`. The Qwen4 loader splits the injection rows out
  of that matrix, and the new module falls back to the default 4-bit setting.
  **Inferred** for a release: a per-path bit override on a tensor the loader
  splits is a load hazard. Test loading in oMLX and mlx-vlm at pinned revisions
  before publishing, and prefer override keys that survive the split.
- oMLX [#5924](https://github.com/jundot/omlx/pull/5924), closed without merge.
  The most specific Apple Silicon numbers posted so far (**Reported**):
  `Qwen4-35B-A3B-oQ4e-mtp` on an M1 Max 32 GB with the table on mmap and MTP on
  went from 5.99/9.13 to 10.14/10.81 tok/s (two runs) with HC fusion kept under
  MTP. The author reports ~111–177 ms per 4-token verify cycle (~11 tok/s)
  against ~58 tok/s without MTP. The per-cycle cost splits into 8-bit
  hyper-connection verify projections (~50.8 ms), 4× unique experts (~31.6 ms)
  and PLE mmap lookups (~16.9 ms). **Not established**, but the hypothesis worth
  testing: at that revision, MTP is a net loss on a 400 GB/s machine with an
  offloaded table, and trunk precision (8-bit HC) feeds directly into verify cost.
- mlx-vlm [#2897](https://github.com/Blaizzy/mlx-vlm/pull/2897), merged
  2026-12-03 23:04 UTC (`bb224121`): Qwen4 and Qwen4-MoE, multimodal and
  text-only, sharded or combined PLE tables. Open:
  [#2899](https://github.com/Blaizzy/mlx-vlm/pull/2899) (load the native Qwen4-MoE
  MTP head: `load_drafter()` missed it because only Qwen4-Exp types were
  registered) and [#2900](https://github.com/Blaizzy/mlx-vlm/pull/2900) (keep MTP
  prompt state across prefill chunks). **Inferred:** in mlx-vlm `main` today, the
  MTP head in oQ/nace/JANG builds is not used for drafting.
- mlx-lm: [#2140](https://github.com/ml-explore/mlx-lm/pull/2140) (text-only
  Qwen4 MoE through `qwen4_exp`; the tokenizer is remote code needing tiktoken and
  xgrammar, and `mlx_lm.generate` needs `--ignore-chat-template`) and
  [#2141](https://github.com/ml-explore/mlx-lm/pull/2141) (image input), both
  draft. The last merged Qwen4-family change is #2112 (QSA sparse attention,
  2026-12-01). MLX core had no Qwen4 commits in the window.

**Quantization results.**

- No oQh, QuaRot/SpinQuant-style or other rotated Qwen4 MLX build exists apart
  from Osaurus's JANGHT3.0 (Hadamard-32/128 experts). No published oQh number on
  Qwen4 was found. A CUDA-side `llm-net/Qwen4-35B-A3B-ConvRot-INT8` appeared at
  06:04 UTC without a card that was read here.
- Fidelity numbers against BF16 exist only on the two JANG cards (above). The
  Shiftedx Quality card's own bench reports, at high reasoning effort on an M4
  Max 64 GB, tool calling 5/6, agentic 2/2, long-context 5/15, quality 4/10,
  vision 1/4. Several failures were fenced JSON, which it counts as failures.
  **Reported**; there is no matched baseline, so it says nothing about the quant.
- No report was found on which quant preserves MTP acceptance or tool-call
  accuracy on Qwen4. Web search indexes had no Qwen4 coverage yet; results
  returned Qwen3.5/3.6 material, deliberately not used here.
- 23 MLX repos exist, all created 2026-12-03 22:29 to 2026-12-04 05:49 UTC.
  Unsloth's GGUF discussions show demand at the low end: "Why is it so big?",
  a VRAM + RAM + Engram-NVMe calculator, nvfp4 requests. The official repo has a
  "too fat to be local" thread. Titles only; bodies not read.

## Gap analysis

Ranked by how many Apple Silicon users each gap leaves without a good option.
**Inferred** from the tables above; demand is not measured.

1. **24 GB tier, standard format, MTP, protected trunk.** With the table on SSD,
   the only standard-format 24 GB fit is uniform 3-bit with an unprotected trunk
   and no MTP. JANGHT3.0 covers the tier, but only in Osaurus. The oMLX
   PLE-offload path already exists to serve this tier; it lacks a checkpoint sized
   for it.
2. **Quality evidence.** No `mlx-community` Qwen4 release states a KL,
   top-1 agreement or task score against BF16. A release with matched,
   reproducible fidelity numbers against the existing oQ3e/oQ4e/uniform builds
   would be differentiated even at an ordinary size.
3. **Rotated experts in a runtime most Mac users can install.** oQh is wired for
   Qwen4 in oMLX but unpublished; JANGHT is Osaurus-only. The −32% KL claim at
   oQ3.5 on Qwen3.6-35B-A3B is the strongest published lever in this size
   class, and it is untested on Qwen4.
4. **Between oQ3e (19.0 GB offloaded) and oQ4e (23.5 GB).** oQ3.5 (expert
   down-projections at 4-bit) is unpublished. It is the level oQh's headline
   number was measured at.
5. **Table precision as its own axis.** Every MLX table is ≥4-bit; GGUF already
   offers four swappable table precisions. Lower-bit tables cut download
   (12.8 GB → 10.2 GB at 3-bit g32) but not wired memory when offloaded.
   Literature suggests 4-bit is the safe floor without fine-tuning. Second-order
   for a first release.
6. **mxfp4/nvfp4 variants** — no Qwen4 MLX build. Speed and quality on Metal
   relative to affine are **not established**, and the oMLX table reader would
   need nvfp4 support.

## Recommendation: first-release configurations

Sizes are **Derived** from the component parameter counts above and the
storage cost of each MLX format. Trunk and MTP bytes are taken from the
published oQ3e/oQ4e headers. Tier claims use the 75% rule and the oMLX 1.05
allowance and are **Inferred** until measured.

### 1. 32 GB (table on SSD) / 48 GB (table resident) oQ3.5 build, e versus h decided by measurement (gaps 2, 3 and 4)

| Component | Bits | Bytes |
|---|---|---:|
| Routed experts | oQ3.5: gate/up 3-bit g64, down 4-bit g64 (3.83 bpw). In the h arm, the same budget as rotated row-scale codes | 15.4 GB |
| Trunk | oQ3e/oQ4e-like 6–8-bit | 2.6–2.9 GB |
| MTP / vision | 4-bit / BF16 | ~0.5 / 0.89 GB |
| n-gram tables | 4-bit g32 | 12.80 GB |
| **Total on disk** | | **~32.2–32.5 GB** |
| **Resident, table on SSD / in RAM** | ×1.05 | **~20.4–20.8 GB / ~33.8–34.1 GB** |

**Derived** fit: 32 GB at 128K with the table on SSD (≈23.7–24.1 of 25.8 GB),
where oQ4e-mtp fits only at 32K. 48 GB with the table resident. Build both
oQ3.5e and oQ3.5h from the same imatrix and plan. Ship h only if its KL
improvement over e clears a margin fixed before the run, and accept that h is
oMLX-only; otherwise ship e. Either way it is the first Qwen4 oQ3.5 build, and
the h arm is the first Qwen4 oQh test anywhere.

### 2. 24 GB-tier SSD-PLE build (stretch; fills gaps 1 and 2)

| Component | Bits | Bytes |
|---|---|---:|
| Routed experts | oQ2.7-style plan: gate/up 2-bit g64, down 3-bit g64, sensitivity-chosen layers raised to 3-bit, 2.8–3.0 bpw | 11.3–12.1 GB |
| Trunk (GDN, QSA, indexer, hyper-connections, shared expert, embed, head, PLE projections) | oQ3e-like 5–8-bit, router BF16 | ~2.6 GB |
| MTP | 4-bit, connectors full precision | ~0.5 GB |
| Vision | BF16 (or omitted in a `-text` sibling) | 0.89 GB |
| n-gram tables | 4-bit g32, offloaded by default | 12.80 GB |
| **Total on disk** | | **~28.1–28.9 GB** |
| **Resident, table on SSD** | ×1.05 | **~16.0–16.8 GB** (text-only ~15.1–15.9) |

**Derived** fit: 24 GB at 32K context (≈17.3–18.1 GB of 19.3). At 128K the
vision build needs ≈19.4–20.2 GB and does not fit; the text-only variant needs
≈18.4–19.3 GB, at the edge, so 128K on 24 GB should not be promised. A 32 GB Mac runs it at 128K with headroom. Use standard affine
(oQe rounding), not oQh, so it loads beyond oMLX. Keep the table at group 32 so
both oMLX's and mlx-vlm's offload paths accept it. It is about 2.9 GB larger
than JANGHT3.0's experts in exchange for the standard format; whether it
matches JANGHT3.0's fidelity is **not established** and must be measured, not
argued.

Rank 1 is the 32/48 GB build. The inventory's oQ4e-mtp figures agree with the
arithmetic here: about 37 GB resident, about 23.5 GB with `qwen4_ple_ssd_offload`
(**Derived** here: 37.0 / 23.5 GB). The table is 36% of the bytes at 4-bit g32,
and oMLX will not quantize an offloaded table below 4 bits. So the resident
footprint is set by experts plus trunk, and the table decides only whether a
48 GB Mac can hold it in RAM. oQ4e-mtp does not fit a 32 GB Mac at 128K (it needs
the 36 GB tier) and leaves about 0.5 GB at 48 GB with the table resident
(37.0 + 0.5 + 0.7 of 38.7 GB at 32K; at 128K it needs the 64 GB tier). The oQ3.5
build fits 32 GB at 128K offloaded, and 48 GB resident with ≈3.4–3.7 GB spare at
32K and ≈1.3–1.6 GB at 128K. Those are the largest Mac tiers
(32/36/48 GB) where the choice is still constrained. A 24 GB build is rank 2: it
opens a tier, but needs sub-3-bit experts with no published Qwen4 fidelity
evidence in standard format. The 5924 report below also suggests MTP is not yet
a net win in oMLX at these sizes, which weakens the case for spending bytes on
MTP at the lowest tier.

### Must be measured before either release

All on pinned checkpoint, oMLX and mlx-vlm revisions, with arms matched in time
as `EVIDENCE.md` requires:

1. Load and generate correctly in oMLX and in mlx-vlm (and mlx-lm once
   `qwen4_moe` lands), for text, image input, tool calls and MTP on/off. Record
   which loaders need trust-remote-code.
2. Fidelity against BF16 (or a stated 8-bit proxy where BF16 does not fit), on
   held-out generated prompts across code, chat, tool calling, non-English text,
   long context (>2,048 tokens, so QSA's sparse path runs) and image input.
   Report KL (mean and median), top-1 agreement and ΔNLL, with
   `mlx-community` 3bit, oQ3e-mtp and oQ4e-mtp on the same prompts in the same
   session. JANGHT3.0's numbers come from a different set and are not
   comparable.
3. A small task score (e.g., GSM8K/MBPP subsets) as a sanity floor, not a
   leaderboard.
4. Peak wired and total memory with the table on SSD at 8K/32K/128K, on a real
   24 GB (or 32 GB) machine, or under a stated memory emulation. Include the
   page-cache footprint of the table.
5. Decode and prefill throughput with the table resident vs on SSD, cold and
   warm page cache, to replace the source's unmeasured "2.5×" with a number.
   MTP acceptance and net speed at the supported depths.
6. For build 2, KL of oQ3.5h vs oQ3.5e with the decision margin written down
   first. For build 1, the same ablation for the table at 4-bit vs 3-bit g32,
   recorded even if the release keeps 4-bit.
7. Expert routing coverage of the calibration set on image prompts (the MODE
   concern). If some experts never see vision tokens, say so on the card.

**Not established** by this survey, and not to be read into it: that either
build fits its tier in practice, that oQh helps on Qwen4, that sub-3-bit
experts preserve Qwen4 quality, that PLE offload costs 2.5× decode, or that
there is user demand at any tier.

## Sources

Checked 2026-12-04. Hub revisions are the ones whose headers were read.

- Official checkpoint: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `849378c8db0d`; [Qwen4 release overview](https://huggingface.co/blog/qwen4)
- MLX repos (API `?blobs=true`, `config.json`, safetensors headers):
  [mlx-community/Qwen4-35B-A3B-3bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit) `1eb06ea4deb5`,
  [-3bit-text](https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit-text) `4516e87f30a7`,
  [-4bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) `8f55c0174eea`,
  [-4bit-text](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text) `a273992c21ff`,
  [-6bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-6bit) `019909c5435a`,
  [-6bit-text](https://huggingface.co/mlx-community/Qwen4-35B-A3B-6bit-text) `fecea25b27ab`,
  [-oQ3e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) `ef6dc3d4873e`,
  [-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) `1818a053e7a7`,
  [-oQ6e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp) `4d0d781bd280`;
  [unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit) `5bd475d47656`;
  [nace-ai/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/nace-ai/Qwen4-35B-A3B-MLX-4bit) `9f7f34451991`;
  [Shiftedx/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/Shiftedx/Qwen4-35B-A3B-MLX-4bit) `f8124cd01965`;
  [Shiftedx/Qwen4-35B-A3B-MLX-Quality](https://huggingface.co/Shiftedx/Qwen4-35B-A3B-MLX-Quality) (card and config only);
  [cguldogan/Qwen4-35B-A3B-8bit](https://huggingface.co/cguldogan/Qwen4-35B-A3B-8bit) `20ec82e03ee0`;
  [ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit) (index only);
  [OsaurusAI/Qwen4-35B-A3B-JANG_4M](https://huggingface.co/OsaurusAI/Qwen4-35B-A3B-JANG_4M) `47b7d57d6f04`;
  [OsaurusAI/Qwen4-35B-A3B-JANGHT3.0](https://huggingface.co/OsaurusAI/Qwen4-35B-A3B-JANGHT3.0) `1a8f8703c352`
- GGUF: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `85a51187d937`; [Jfish123/Qwen4-35B-A3B-Smart-16GB-GGUF](https://huggingface.co/Jfish123/Qwen4-35B-A3B-Smart-16GB-GGUF)
- oMLX upstream [jundot/omlx](https://github.com/jundot/omlx) at `46a31ded`: `docs/oQ_Quantization.md`, `omlx/oq.py` (table policy), `omlx/oqh/targets.py`, `omlx/model_settings.py`, `omlx/engine_pool.py` (`_qwen4_ple_offload_status`), `omlx/admin/model_recommender.py`, `omlx/patches/mlx_vlm_qwen4_exp_compat/{residency.py, vendor/…/language.py}`
- [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) at `3c5fda5`: `mlx_lm/LEARNED_QUANTS.md`, `mlx_lm/convert.py`, `mlx_lm/quant/awq.py`, `mlx_lm/utils.py`; PRs [#2140](https://github.com/ml-explore/mlx-lm/pull/2140) and [#2141](https://github.com/ml-explore/mlx-lm/pull/2141) (draft at the time of writing)
- [Blaizzy/mlx-vlm](https://github.com/Blaizzy/mlx-vlm) at `bb224121`: `mlx_vlm/models/qwen4_moe/`, `mlx_vlm/models/qwen4_exp/ple_storage.py`
- [ml-explore/mlx](https://github.com/ml-explore/mlx): [`mlx.core.quantize` modes](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html), [`set_wired_limit`](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_wired_limit.html), `mlx/backend/metal/allocator.cpp`
- Memory limit: [Apple `recommendedMaxWorkingSetSize`](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize), [Apple developer forum 732035](https://developer.apple.com/forums/thread/732035), [16 GB Mac report](https://levelup.gitconnected.com/a-16gb-mac-mini-gives-local-ai-11-8gb-not-16-googles-12b-model-still-fit-with-4-6gb-left-43965e5f1a73)
- [mlx-vlm quantization notes (activation quantization only on CUDA)](https://www.mintlify.com/yocxy2/mlx-vlm/advanced/quantization); [mlx-optiq on PyPI](https://pypi.org/project/mlx-optiq/)
- Papers: [2610.31646](https://arxiv.org/abs/2610.31646), [2610.21810](https://arxiv.org/abs/2610.21810), [2607.07388](https://arxiv.org/abs/2607.07388), [2601.07372](https://arxiv.org/abs/2601.07372), [2605.23078](https://arxiv.org/abs/2605.23078), [2606.00079](https://arxiv.org/abs/2606.00079), [2606.04980](https://arxiv.org/abs/2606.04980), [2606.17118](https://arxiv.org/abs/2606.17118), [2611.10649](https://arxiv.org/abs/2611.10649)
