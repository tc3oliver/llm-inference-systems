# Optimization recipes: the order that worked on Qwen4, and what did not pay

A procedure for a new model, written from one worked case, Qwen4-35B-A3B on one 64 GB machine. It does not replace
the [playbook](new-model-optimization-playbook.md) (what to ask and how to grade); it is the order of the tools, with
each step's evidence. Numbers live in the linked data files, not here. Where a step has no Qwen4 evidence yet it says so.
Which optkit tools have run on which architecture (Qwen4, Qwen3.5/3.6 MoE, dense Qwen3.5) is the
[capability table](optkit-architectures.md#capability-table) in `optkit-architectures.md`.

## The procedure

| # | Step | Tool | Qwen4 evidence |
|---|---|---|---|
| 1 | Break the checkpoint into components with stored bytes: PLE table, routed experts, GDN, attention, HC, router, shared expert, `lm_head`, embeddings, MTP, vision. Headers only. | `tools/optkit/adapter.py` | sizes quoted in [ple-precision](../research-threads/qwen4-compression/ple-precision.md) and [reap-pruning](../research-threads/qwen4-compression/reap-pruning.md) |
| 2 | Turn bytes into decode bytes: which components are read per token, which are gathers. Do this by arithmetic first, then test it, because the arithmetic misled here (see "tried, did not pay"). | `adapter.py`, [survey](../research-threads/qwen4-compression/survey.md) | [topk-reduction](../research-threads/qwen4-compression/topk-reduction.md) |
| 3 | Fix the quality instrument before any arm: mean KL and top-1 against the BF16 reference on a seeded corpus, and check that an unchanged arm reproduces the recorded number. | `tools/quant_kl` | the k=8 config-copy arm reproduced the recorded KL ([topk data](../research-threads/qwen4-compression/data/README.md)) |
| 4 | Sensitivity probes, one component per arm, everything else byte-identical to the base (a transplant, never a rebuild: rebuilds drift other tensors). | `scripts/requant_tensors.py`, `tools/optkit/topk_arm.py` | [ple-precision](../research-threads/qwen4-compression/ple-precision.md), [gdn-bits](../research-threads/qwen4-compression/gdn-bits.md) |
| 5 | Put the measured (component, option, bytes, KL delta) rows in one table and let the allocator propose a combination under a byte target. Its output is a prediction. | `tools/optkit/bit_alloc.py` | [`options.jsonl`](../research-threads/qwen4-compression/data/raw/bit-alloc/options.jsonl) |
| 6 | Build the proposed combination as its own arm and compare it with a pure quantization of the same size, on KL and on decode matched in time. A proposal is not a result until this passes. | `tools/optkit/compare.py`, `tools/quant_kl` | PLE 2-bit against oQ3.5h-hc8 in [ple-precision](../research-threads/qwen4-compression/ple-precision.md) |
| 7 | Release gates: the serving path engages (kernel probes, not source reading), memory under cap, task scores, card claims audited. | `harness/`, `evals/`, qwen4-mac release notes | [qwen4-mac/release](../research-threads/qwen4-mac/release/) |

Rules that held across every step:

- Predeclare the arm and the reading rule before the run; if you must edit it afterwards, say so in the file.
- A control of the same size and kind (a published lower-bit quantization) decides whether an arm counts. An arm
  that ties its own base on speed has not beaten the control by tying it.
- Read the first output of a GPU job early and check it against a recorded number before the rest of the run is trusted.
- Recheck what a config flag defaults to in the code, not in `config.json`: `norm_topk_prob` is absent from the
  Qwen4 checkpoint config and defaults to true in the config class. A first statistics run assumed the opposite.

## The allocator, and what it cannot do

`bit_alloc.py allocate` chooses at most one measured option per component to reach a byte saving at the least summed
KL delta. It is exact over the options it is given and says nothing about options it is not given. Three limits:

1. **Additivity is assumed (Inferred).** The summed KL delta adds per-component deltas that were each measured with
   everything else at base. Interactions are not modelled, so every output is a prediction to confirm at step 6.
   One check exists, and it is a different kind of component: summing single-layer skip deltas predicted three nested layer-skip sets to within about 6% ([layer-skip](../research-threads/qwen4-compression/layer-skip.md), Measured, three sets, one checkpoint). It does not cover quantization-bit options, whose interactions are untested.
2. **Noise is not modelled.** The thread's own note puts differences under about 0.001 mean KL inside the noise of the
   estimate; an option whose delta is that small is chosen or dropped on noise ([ple-precision](../research-threads/qwen4-compression/ple-precision.md)).
3. **Only stored bytes.** An option that changes speed without changing bytes (top-k) cannot be expressed. Speed needs
   its own arm and its own matched-in-time measurement.

The Qwen4 options table holds the PLE-table, GDN-projection and `lm_head` rows. A GDN option must move all four input
projections of a layer together, or the fused GDN path is lost, so a component-level option here is a whole-trunk
choice; it does not see per-layer choices. Rows that mix two effects (the GDN rows mix bits with rounding method) carry a
control row, and the allocator does not subtract it.

**Allocator v2: a decode cost model and a quality constraint** ([allocator-v2](../research-threads/qwen4-compression/allocator-v2.md), `tools/optkit/cost_model.py`,
`tools/optkit/pareto_front.py`, `data/raw/allocator-v2/`).
- *Speed.* The cost model predicts MTP-off decode ratios from bytes read, the fused-plan rule and a kernel-family term. It
  failed its predeclared backtest on the first data (two oQ4e predictions off by +39% and +43%: the oQe term could not be
  identified with its only session held out). After a second matched oQ4e session it passes the same rule: 37 of 37
  held-out predictions within 7%, largest error 5.1%, no rank inversion (Derived, leave-one-session-out). The oQe term
  is reproduced for one build measured twice, not validated for the family, so oQe builds stay off the front. MTP-on
  speed is not modelled, and the MTP-off ranking does not carry over to it (Observed in the matched sessions).
- *Quality.* Mean KL predicts the `tools` score (n = 200) for builds that change only bit widths or the PLE table: six
  builds sit within 0.8 points of a line fitted to them. Four builds that changed structure (REAP 19, REAP 19 + PLE2,
  oQ3.5h-hc8-ple2-u5 and C1, the last two with GDN projections requantized) score 5 to 7 points below what their KL
  implies, each interval excluding the line (Inferred; the width/structure grouping was made after seeing the scores).
  So the front treats GDN-projection requantization and expert pruning as carrying a tools risk and requires a measured
  tools score before such a candidate counts. Which part of a GDN change carries the loss is the subject of the
  Stage 1 measurement in the same file, still being graded.

## Tried, did not pay (Qwen4, one machine, research build)

| Idea | Why it looked good | What the data says | Evidence | Class |
|---|---|---|---|---|
| Route fewer experts per token (static k) | The 8th pick carries little weight; routed experts are a large share of stored bytes | Decode barely moved with k and KL rose steeply; on the MTP-off cells every arm lost to the lower-bit control, and the few MTP-on passes of the rule were not gains over the arm's own k=8 | [topk-reduction](../research-threads/qwen4-compression/topk-reduction.md), `data/raw/topk-reduction/` · Measured (KL, matched-in-time speed) | (a) nine arms on three checkpoints, speed matched in time. (c) for the oQ4e arms: the fused routed-decode plan is built only for k in (8, 10) (`omlx/patches/qwen35_moe_routed_decode.py:108,690`), so every k below 8 also lost fusion there (Inferred; the no-fusion arm separates it) |
| Drop picks below a weight threshold | Variable k should keep more quality per dropped pick | Slightly better KL than static k at equal mean k, but the kernels have no variable-k path, so no speed number exists | [topk-reduction](../research-threads/qwen4-compression/topk-reduction.md), `data/raw/topk-reduction/` · Measured (KL only; no speed number exists) | (a) four threshold arms, KL only. (c) the fork has no variable-k kernel path (`omlx/patches/qwen35_moe_routed_decode.py:108,690` key on a fixed k), so no speed number could exist |
| Prune the experts the synthetic calibration never used | The synthetic mix showed many dead experts | Natural text uses nearly all of them; the dead list was an artefact of the calibration text | `data/raw/expert-stats/` · Observed | (b) one comparison of two calibration mixes, one seed; an observation about the mix, not a test of pruning |
| Prune routed experts by REAP saliency (19%) and stack the 2-bit table | Pruning and the table shrink different tensors, so the savings could add; at 26.7 GB it beat the same-size lower-bit build on KL | KL 17% lower at equal size and tool tasks within margin, but decode 0.88 to 0.91 of the control, MTP head does not load, vision lower; not a release candidate. **Keep a pruned expert count a multiple of 32 on this runtime:** the fused router and routed-decode paths switch off otherwise (`omlx/patches/qwen35_moe_router.py:690-698`, applied to Qwen4's MoE block at `:779-799`); P19 kept 208. Affine (oQ4e-type) arms need a multiple of 128 for the folded routed-decode path (`omlx/patches/qwen35_moe_router.py:515-526`). Inferred from source; the speed effect was not isolated; see [expert-pruning-revisit](../research-threads/qwen4-compression/expert-pruning-revisit.md) | `research-threads/qwen4-compression/combo-reap-ple.md` · Measured (KL, tasks, speed); the `% 32` rule Inferred | (b) one seed, one calibration mix, one run per arm. (c) two failures trace to the runtime or a missing key: the `% 32` router condition (`omlx/patches/qwen35_moe_router.py:696`) and the unset `mtp_num_experts` (`omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:5042-5046`), both Inferred from source |
| Merge similar experts by averaging weights | Fewer experts at the same router width | In the BF16 reference no two experts are close in weight space, even after permutation alignment, and on natural text the closest pair of experts' outputs is still far from identical (no pair within 1.0 of a 1.414 uncorrelated reference); the predeclared gate failed in every layer and no merged arm was built | [expert-merging](../research-threads/qwen4-compression/expert-merging.md), `data/raw/expert-merging/` · Observed (weight and output distances) | (a) the premise, over all 40 layers; no merged arm was built, so merged-model quality was never measured |
| Low-rank factors in place of quantization | Projections have a few dominant directions | Spectra are nearly flat in the tail; at equal error the factors cost more bytes than a 3-bit quantization except in a megabyte-scale sliver | [low-rank](../research-threads/qwen4-compression/low-rank.md), `data/raw/low-rank/` · Observed (spectra), Derived (bytes) | (a) 135 tensors read and (d) byte arithmetic; weight-space energy only, not activation-whitened |
| Expert pruning, merging and cross-expert weight sharing, closed 2026-12-06 | Fewer or shared experts should shrink the model; the 25% least-routed experts (64 of 256) carry a median 1.9% of routing mass per layer (at most 4.0%), and the 18.75% least-routed (48) a median 1.1% (at most 2.0%): per layer, the sum of the n smallest entries of the `mass` field over the sum of all, category `all` of `data/raw/expert-stats/oq4e-natural-seed0.jsonl` (Derived) | Pruning: P25 loses to the same-size lower-bit control, P19 has 20% lower mean KL but a worse tool_json p99 and, with PLE2, loses decode speed (0.88 to 0.91 of the control), cannot serve MTP and scores lower on vision, and a token still reads 8 experts, so pruning gives no decode saving. P19's tools and GSM8K scores pass the predeclared task rule (`combo-reap-ple.md`). Merging: no expert pair is near in weight space (max cosine 0.012) or in output (closest pair 1.064, gate 0.5 met in 0 of 40 layers). Sharing a basis across experts: a maximum pairwise cosine of 0.012 makes the stacked expert matrices close to orthogonal as flattened vectors, which suggests (Inferred, no spectrum computed) that a basis shared across experts would need a rank near the expert count; it does not rule out low-rank structure inside each expert matrix, which was not measured here. Not tested: task evals of P25, HumanEval of any pruned arm, a routing-weighted merge distance | [reap-pruning](../research-threads/qwen4-compression/reap-pruning.md), [combo-reap-ple](../research-threads/qwen4-compression/combo-reap-ple.md), [expert-merging](../research-threads/qwen4-compression/expert-merging.md) · Measured (KL, task scores, speed), Observed (similarity distances), Derived (routing mass), Inferred (basis rank) | Summary of the three rows above plus: (d) the basis-sharing claim is arithmetic on one cosine, Inferred, no spectrum computed |
| GDN projections at 4 or 5 bits, `lm_head` at 4 bits | GDN projections are the largest per-token read in the trunk (8-bit), `lm_head` the next | MTP-off decode rose 6% to 8% for GDN 4-bit, under half the 17.5% byte cut. Every arm exceeded 1.10x base KL (GDN 5-bit 1.22x, GDN 4-bit 1.58x, `lm_head` 4-bit 1.54x). With MTP on, the gain moved with acceptance, not bits | [gdn-bits](../research-threads/qwen4-compression/gdn-bits.md), `data/raw/gdn-bits/` · Measured (KL; MTP-off speed matched in time) | (a) four arms against base, speed matched in time; one build, one seed |
| Skip the least sensitive decoder layers | A skipped layer reads no weights, so whole-layer removal should cut decode time directly | Even the least sensitive single layer costs about the whole base-to-control KL gap; skipping 6, 8 or 10 layers gave mean KL 0.246, 0.307, 0.414 against the control's 0.063, so the stop rule ended the test before any speed run. Single-layer deltas summed to within about 6% of the measured sets | [layer-skip](../research-threads/qwen4-compression/layer-skip.md) · Observed (KL), Derived (stop rule) | (a) all 40 layers scored plus three nested sets; stopped by the predeclared rule, so no speed run exists |
| Distill the oQ4e expert scales and biases toward BF16 (DWQ) | Same size by construction, and the scales are what quantization error lives in | Run r1 (layers 2-39, lr 1e-5) was stopped after step 130 with rising loss and a step-100 KL of 0.0644 against 0.0308. The cause traced to the fused hyper-connection kernel: the plain forward it trained through differed from the served one by KL 0.019. With a straight-through wrapper (served value, gradient through the plain path), block-wise DWQ (400 sequences, 23 minutes, under 30 GiB) lowered full-set held-out KL by 9.3% (0.0304 to 0.0276), in the synthetic categories only: wikitext, the real-text category, did not improve (+1.0%). So it lowers in-distribution KL only. Trained on real text alone (400 wikitext sequences) it lowered wikitext KL by 3.0% (at the noise floor of 16 sequences), the full-set mean by 2.2% and raised tool_json by 6.7%; neither run met the candidate gate (mean at or below oQ4h-hc8's 0.0282 and wikitext at least 3% lower). Not tested: more real text, task evals, speed | [dwq](../research-threads/qwen4-compression/dwq.md), [dwq-diagnosis](../research-threads/qwen4-compression/dwq-diagnosis.md) · Measured (one run per setting, held-out KL) |
| LoRA or QAT recovery on top of oQ3.5h or ple2 (paper check, 2026-12-06) | A small adapter could absorb quantization error at no byte cost | Closed on paper, nothing run. The oMLX adapter loader refuses MoE experts and cannot target the PLE table, `lm_head` or embeddings: experts and PLE are 87.8% of stored bytes (89.0% with `lm_head`), the reachable trunk 4.3%. A `LoRALinear` wrapper fails the `QuantizedLinear` check that gates the fused attention projections, so a speed loss is likely. Merging into 8-bit weights rounds the update away; merging the reachable trunk into BF16 adds up to about 1.3 GB. Training on an oQh base needs a differentiable Hadamard port. Open diagnostic, not run: forward-only KL with fused kernels off against on | [lora-recovery](../research-threads/qwen4-compression/lora-recovery.md) (oMLX file and line references there) · Derived (bytes), Inferred (code read) | (c) the adapter loader refuses MoE experts and cannot target the PLE table (`omlx/lora_adapters.py`, references in the linked file) and (d) byte shares; nothing was run |
| Training-free low-rank error compensation (EoRA/QERA-style, closed form, 2026-12-07) | Fits the quantization error itself, no training, and the factors could run as one extra dense matmul per tensor or active expert | At 1% of the sampled bytes, rank allocated greedily, the correction captures 3.0% of the activation-weighted error of experts plus trunk; the same bytes spent on +1 bit capture 12.3%. Killed on both predeclared conditions (under 20%, and under +bits). The 4-bit experts hold 99.5% of the weighted error and their error spectrum is flat (rank 1 captures 0.73% of an expert matrix's error for about 0.9% of its bytes). On the 8-bit trunk low rank captures 32%, but the trunk is 0.46% of the error. A zero-byte per-group scale and bias refit removes 0.76% | [error-compensation](../research-threads/qwen4-compression/error-compensation.md), `data/raw/error-compensation/` · Observed (per-tensor error and spectra), Derived (allocations) | (a) 2,349 tensors of 3 layers plus `lm_head`, one checkpoint (oQ4e), CPU; diagonal activation weighting only, so (d) the comparison is arithmetic over those rows; no KL run |
| Image-aware calibration of the oQ sensitivity map (parked, 2026-12-07) | Calibrating on image plus text should move bits toward what vision uses | The image-aware map ranks layers differently (Spearman 0.857 to 0.868 against the text map, under the 0.9 line), but the oQ4e level-4 plan is identical for the production, an inverted and a flat map: the always-on ladder saturates before the byte budget, so the map's order cannot change the result. On oQh, `reinvest` moves 6 of 120 routed-expert widths by one bit, at the same size (91/29 split kept). Whether that changes vision quality was not measured; the n = 60 vision eval cannot resolve it | [image-calibration](../research-threads/qwen4-compression/image-calibration.md), `data/raw/image-calibration/` · Observed (rankings, plan diffs), Inferred (why the plan saturates, from code) | (a) nine cross pairs and a map control on CPU; (b) the text arm's noise floor is void (its three seeds drew one corpus sample); no vision result exists |
| Quantize the KV or QSA cache (affine 4/8, TurboQuant) | The cache is a memory and bandwidth cost at 32K to 64K | No arm differed from off: every speed within 1% and the 128-token output identical in all 15 runs, because no arm quantized anything on this build; nothing supports or refutes KV quantization for Qwen4 | [kv-state-quant](../research-threads/qwen4-compression/kv-state-quant.md), `data/raw/kv-state-quant/` · Measured (speed, output hash), Inferred (the cache was never converted) | (c) the scheduler's eligibility check is false for the QSA cache class (Inferred from source; lines in the linked file); the sidecar-dtype family was never run |

### Evidence class, and what would reopen each row

Classes: **(a)** method-level, several runs or arms; **(b)** a single run or a single setting; **(c)** blocked by the current
runtime or a missing config key, cited to a source line; **(d)** closed on paper by arithmetic. Several rows carry more than
one. The class is a statement about the evidence, not about whether the idea is good, and no result above was reworded for it.

| Row | What would reopen it |
|---|---|
| Static k | A fused decode path that accepts k below 8 on affine checkpoints, then the oQ4e arms re-run against the no-fusion arm; a drafter-aware MTP check |
| Weight-threshold picks | A kernel that handles a per-token variable number of picks; until then KL is the only measurable axis |
| Dead-expert pruning | Nothing: a retired question. A different calibration corpus would change the dead list, which is the finding |
| REAP + PLE2 | A 192- or 224-expert build (multiple of 32), the MTP head left at 256 through `mtp_num_experts`, image-token calibration, sensitivity-weighted per-layer counts (needs a fork patch), and a repeat with a second seed and calibration mix; the predeclared POC is in [expert-pruning-revisit](../research-threads/qwen4-compression/expert-pruning-revisit.md) |
| Merging | A routing-weighted merge distance, or merging with a recovery step, either of which the distance gate here does not test |
| Low-rank | An activation-whitened factorization (needs a calibration forward pass) or the other PLE layers' spectra, 4 of 128 shards of one layer were read |
| Expert pruning, merging and sharing (summary) | As the three rows above; a computed spectrum inside one expert matrix for the sharing claim |
| GDN bits, `lm_head` | A control that separates the rounding method from the bit width, which the arms here mix |
| Layer skip | A cheaper per-layer lever (for example MoE-only skip, which the sensitivity table also scored) or a recovery step after skipping |
| DWQ | A finished run or other learning rates, the two things the row lists as not tested |
| LoRA / QAT | An adapter loader that reaches experts and PLE, or the forward-only fused-kernels-off diagnostic the file names |
| Low-rank error compensation | Full-covariance weighting (EoRA proper, needs a calibration forward pass for per-layer X^T X) that lifts an expert matrix's capture at rank about 1 from 0.7% to over 20%; otherwise the flat expert error spectrum leaves +bits ahead |
| Image-aware calibration | A vision eval with n large enough to resolve 2 to 3 points, or an image-prompt KL against BF16 on the 6 affected expert tensors; at levels 3 to 3.5 or 5 the oQ4e plan does depend on the map (an exploratory re-plan at 3.5 moved 15 tensors) |
| KV / QSA cache quantization | A build whose scheduler converts the QSA cache; then the arms, the needle pass and the sidecar-dtype family can be run for the first time |

Not rows: visual-token resizing is not a negative ([visual-tokens](../research-threads/qwen4-compression/visual-tokens.md): a
smaller image budget cut TTFT about 31% and did not lose accuracy on a synthetic task; training-free token pruning methods
were not run). No structured-pruning arm was ever built; [low-rank](../research-threads/qwen4-compression/low-rank.md) only
bounds it by size (attention is 0.9% of stored bytes).

A negative result here is scoped to the stated build, one seed and the metrics listed in each file; the files say what
they did not test (for example activation-whitened factorization, task-level quality of reduced-k arms).

## Positive result to reuse

Lowering the n-gram table's precision, which oQ quantizes outside its bit budget, gave an arm smaller than the
published lower-bit build with lower mean KL on the same positions ([ple-precision](../research-threads/qwen4-compression/ple-precision.md)).
It is a text-KL result; the same file lists what was not measured.
