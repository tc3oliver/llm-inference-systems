# Mixed precision on the oQ4e path: plan, written before any scoring

Written 2026-12-11, before the first scoring run of this experiment. Labels follow [`EVIDENCE.md`](../../EVIDENCE.md). Hardware class
apple-m4max, 64 GB. Runtime under test: unmodified oMLX v0.8.5 (stable release, upstream `318f6c65`). The BF16 source is the only
quantization input; nothing is quantized from quantized weights.

## Question

Can a per-tensor bit plan for the uncensored Qwen4-35B-A3B keep oQ4e's fused execution path and still beat the existing 4-bit builds on
quality, on speed, or on both, on an unmodified release? Existing builds only compare formats; this asks which tensors deserve more
bits and which can give some back.

## What the runtime allows (Observed, v0.8.5 source, desk reading; no model was loaded for it)

Paths are relative to `omlx/patches/` at tag v0.8.5 (`318f6c65`). Routed experts: `qwen35_moe_gate_up.py` lines 65-110 (gate/up must match, regroup) and
335 (`apply_qwen35_moe_gate_up_fusion`); `qwen35_moe_routed_decode.py` lines 109 (`_BITS`), 578-600 (`_quantized_ok`, affine only, bf16/fp16 scales), 647-685
(shared-expert fold), 685-720 (`_build_plan`, `gu_fmt.fast`, down format separate), 912 (verify window, `WINDOW_MAX_ROWS = 16` at 122); `moe_verify_gather.py` lines
24-26, 259 (`qmv_fast_layout`), 392 (`supported`). GDN: `qwen35_gdn_prework.py` lines 1314 (allowed bits and groups), 1377 (`_canonical_projection`), 1427
(`_one_row_fused_projections`, all four share bits, group, mode). Hyper-connection: `mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_fused.py` lines 47-48 and 663,
`hc_projection.py` lines 45-46 and 263. Verify-window dense routing: `qwen35_verify_qmm.py` lines 99 (`_MIN_ROUTE_N`), 107 (`_SG8_MIN_ROWS = 4`), 808 (`sg8_eligible`), 959
(`mma_eligible`), 1054 (`vk_eligible`, bits 4 or 8, 3 to 6 rows), 1579 (`_verify_route`).

Hidden 2048, expert intermediate 512, 256 experts, top-8, bf16 activations.

| group | stays on the fused path when | free choices |
|---|---|---|
| routed experts (decode and MTP verify window, up to 16 rows) | affine; bits 3, 4, 5, 6 or 8; group 32, 64 or 128; scales and biases bf16 | gate and up must be identical in bits, group and mode (otherwise the gate+up regroup, and with it the fused decode, is not applied); down may differ from gate/up in bits and group; every layer may differ |
| shared expert | gate and up share a format (bits 3,4,5,6,8; group 32,64,128) for the fold into the two launches | down and the shared-expert gate may differ; a mismatch runs composed launches, still correct |
| GDN input projections (qkv, z, a, b) | one shared bits+group+mode across the four (bits 2,3,4,5,6,8; group 32,64,128) | `out_proj` independent; layers independent |
| hyper-connection (down, up, inject) | bits 4,5,6,8; group 32 or 64; down and inject share bits and group | |
| verify-window dense matmul at 3 rows (MTP depth 2) on this GPU | the split-K route takes bits 4 or 8 and large N only (effectively `lm_head`); 4-row sg8 and 7-row mma routes start later | 5- or 6-bit dense projections, and the present 6-bit `lm_head`, fall to stock qmm at depth 2 (Inferred from the routing code; not timed) |
| n-gram (PLE) table, `embed_tokens` | row gathers, no kernel constraint | precision costs size and memory, not bandwidth |

oQ4e as published: experts affine 4-bit g64 (all 120), GDN, attention, hyper-connection, shared expert and the MTP head 8-bit (shared expert g128, the rest
g64), `lm_head` 6-bit g64, `embed_tokens` 8-bit, PLE table 4-bit g32 (12.8 GB of the file). Observed in its `config.json`.
Consequences: the trunk has no bits to add; the places to add are the experts, the PLE table and `lm_head`; the places to take away are experts
(group size, 3-bit in the least sensitive layers) and, at a known KL cost, the trunk.

Stored cost of one step, Derived from the checkpoint headers: one expert projection of one layer is 151 MB at 4-bit g64. +1 bit on it is +33.5 MB
stored and +1.05 MB read per decoded token (8/256 of it); g64 to g32 is +16.8 MB stored; g64 to g128 is -8.4 MB. The PLE table is +2.56 GB per extra bit and
reads nothing per token. `lm_head` 6 to 8 bit is +138 MB stored and +138 MB read per token with MTP off. Bytes per token are a screen only: the
allocator-v2 cost model was killed, so speed is decided by a timed pair, never by this arithmetic.

## What earlier threads already settled (relied on, not repeated; official model)

- Forcing the hyper-connection tensors from 8 to 4 bit raises KL by 0.005 to 0.006 ([`FINDINGS.md`](FINDINGS.md) section 2, this model). Not retested.
- GDN projections at 4 or 5 bit and a 4-bit `lm_head` lose KL beyond the predeclared line ([`gdn-bits`](../qwen4-compression/gdn-bits.md), official model).
  Not retested; only the opposite direction (more bits) is open.
- A 4 to 3 bit PLE table costs +0.0043 KL, 3 to 2 costs +0.0097; the table does not change decode speed ([`ple-precision`](../qwen4-compression/ple-precision.md),
  official model, a different KL corpus). The slope below 4 bits says nothing certain about the slope above it, which is why it is measured here.
- Training-free low-rank compensation and DWQ did not help oQ4e ([`error-compensation`](../qwen4-compression/error-compensation.md), [`dwq`](../qwen4-compression/dwq.md)).
  So the levers here are bit widths and group sizes only.

## Arms and search space

Base and baseline: our own oQ4e build with the official MTP head (built from the BF16 source by the same quantizer, same cached imatrix), the one baseline for KL, size and speed. No published
checkpoint is scored or timed in this line, and no tensor of a published checkpoint enters an arm or a candidate (the earlier plan text that swapped into a published oQ4e is superseded; no arm was built from it).
Numbers already recorded in this repository for other builds may be cited as they stand. Every changed tensor is quantized from the BF16 source by the same quantizer as the base
(oMLX `546aa681`, same cached imatrix), and every other tensor is byte-identical to the base (asserted by the assembly script).

Single-factor arms, stage 1 (global within the factor):

| id | change | stored delta | read per token |
|---|---|---|---|
| ple5 | PLE table 4 to 5 bit, g32 | +2.56 GB | 0 |
| head8 | `lm_head` 6 to 8 bit | +0.14 GB | +138 MB |
| exp-down5 | all expert `down_proj` 4 to 5 bit, g64 | +1.34 GB | +42 MB |
| exp-gu5 | all expert gate and up 4 to 5 bit, g64 | +2.68 GB | +84 MB |
| exp-g32 | all expert tensors 4-bit g32 | +2.01 GB | +63 MB |
| exp-g128 | all expert tensors 4-bit g128 (take-away) | -1.01 GB | -32 MB |

**Expert arms come from full-recipe donors.** A full build takes about 19 minutes, and the Hessian refinement of an expert tensor depends only on that tensor's own BF16 weights, its imatrix, its
(bits, group) and its own layer's original-path inputs, not on other layers' bits (the surveyor's builds of the same recipe with two heads are byte-identical on every non-MTP tensor). So three uniform full-recipe
donors, built from the BF16 source with the same imatrix and recipe as our oQ4e and a per-tensor plan override, cover every expert mix by swapping tensors: D5 (all expert tensors 5-bit g64),
D32 (4-bit g32) and D128 (4-bit g128). The direct control of every expert arm is our refined oQ4e. The earlier idea of round-to-nearest expert arms with a matched control, and the assumption that refinement does not reorder
groups, are dropped: refinement is in every expert arm. Swaps are assembled by `mixed_requant.py` with the donor as the source of the three arrays; the byte plan can shift other tensors' bits when a donor's plan differs,
so every non-swapped tensor of an arm is verified equal to our oQ4e by the script. Plain round-to-nearest from BF16 is used only for groups without a donor (the PLE table and `lm_head`, which the quantizer itself rounds
to nearest; the reproduction check below proves it), each compared with oQ4e unchanged as control (or, if the reproduction check fails, with a control requantized the same way). The plan that pays for itself at matched size,
gate/up 4-bit g128 with `down_proj` 5-bit g64, is assembled from D128 and D5.

Earlier text, kept for the finalists: expert donor tensors come from donor builds of the quantizer with a per-tensor plan override (so they carry the same imatrix weighting as the base);
PLE and `lm_head` are plain round-to-nearest in the quantizer, and the assembly script's reproduction check (requantize the base bit width from BF16, compare with the
base tensor) must pass before any such arm is read. If it does not pass, that arm is void.

Stage 2 (only for a stage 1 factor that passes the keep rule): the same change restricted to four contiguous layer blocks (0-9, 10-19, 20-29, 30-39),
then, where a block separates from the others, to single layers inside it. A cheap weighted-error proxy from BF16, the imatrix and the donor tensors
may rank layers, and is accepted as a ranking only if its order agrees with the measured block order; it never replaces a KL measurement.

Stage 3: compose the passing factors per track: for the matched-size track keep the sum inside +1% by buying back size with the measured take-away arms (g128 or 3-bit in the lowest-gain layers, fewer PLE bits where a shard
measures cheap); for the larger track fill the +8% budget greedily by measured KL gain per stored MB. At most one composite per track goes forward.

## Two size tracks, named before any score

Size decides what a result can claim, so there are two tracks and every result carries its track.

- **Matched size** (the "better quantization" claim): stored bytes within 1% of oQ4e's 35.22 GB (35.2 to 35.6 GB at most, +0.35 GB). Added bits are paid for by
  take-away arms inside the same plan: group 128 on insensitive expert tensors, 3-bit or group 128 in the least sensitive layers, and fewer bits on a part of the PLE table, within what
  [`ple-precision`](../qwen4-compression/ple-precision.md) found (a uniform 4 to 3 bit table costs +0.0043 KL for -2.56 GB; whether some shards cost less is measured here, not assumed).
  Peak physical memory must not exceed oQ4e's by more than the stored increase.
- **Larger** (reported as larger, never as "same class"): a fixed budget of +8% stored, at most 38.0 GB, chosen now. It also has to complete the 128K cell of the
  context sweep on a 64 GB machine with the memory guard unchanged, so that it fits at long context; a plan that does not is not a candidate in this track.

A result in the larger track is compared with our oQ4e and with the best matched-size plan; "lower KL than oQ4e" alone is not a finding there.

## Stage 0: speed probes, before any KL search

"Little bandwidth" is a derivation. 5- and 6-bit unpacking may cost more than the bytes it saves, and `down_proj` at 5 bit is one suspect in the oQh gap
([`decode-gap.md`](decode-gap.md)). So before the KL search, on unmodified v0.8.5, same machine, arms alternated in time (the multiprompt harness
of [`RUNPLAN.md`](RUNPLAN.md): 40 generated prompts, greedy, 256 tokens, MTP off and fixed depth 2):

| probe | arm | change from oQ4e (round-to-nearest from BF16, speed only; no quality claim) |
|---|---|---|
| P1 | down5 | `down_proj` 5-bit g64 in all 40 layers |
| P2 | head8 | `lm_head` 8-bit g64 |
| P3 | head4 | `lm_head` 4-bit g64 |

The control is oQ4e itself. Round-to-nearest is used because only speed is read; a different MTP acceptance rate could move depth 2, so acceptance is reported next to
tokens per second. Engagement is proven from the server log (the lines "fused routed-expert decode engaged" and "fused verify-window experts engaged"
of `qwen35_moe_routed_decode.py`) for every arm that is read; an arm without them is void.

Decision rules, fixed now: if P1 costs more than 2% decode speed at either setting (median paired ratio below 0.98), `down_proj` raising leaves the search space and
only gate/up and group-size steps remain. P2 and P3 are a speed trade (they move MTP-off and depth 2 in opposite directions, by hypothesis): the result is reported
for both settings and neither is adopted for speed unless the depth 2 gain is at least 2% with the MTP-off loss stated next to it. P3 is a quality risk
(a 4-bit `lm_head` lost KL beyond the line on the official model, [`gdn-bits`](../qwen4-compression/gdn-bits.md)) and is KL-scored before it can enter any plan. The P1 result also goes to the
profiling work that tests the oQh `down_proj` hypothesis.

## Calibration and scoring text do not overlap

The quantizer calibrates on its shipped texts (`oqe_calibration_data.json`, the refine texts). The KL corpora are seeded synthetic text in four categories
(code, tool JSON, prose, wikitext test split) at seed 0 and seed 1, generated by `tools/quant_kl` and never written to disk. They are disjoint by construction in provenance, and checked in content:
`scripts/mixed_overlap.py` tokenizes every calibration text and reports how many 32-token windows of each scoring sequence occur in them; the result is in the findings. A nonzero
count is reported with the affected sequences, and the arm numbers are read with and without them.

## Alignment with PROGRAM.md (5aecc1d)

This plan feeds the release selection in [`PROGRAM.md`](PROGRAM.md); where the two differ, PROGRAM.md governs.

- **Objective.** The deliverable is a tensor-wise sensitivity map joined with the kernel compatibility map (the table above), and a search over
  per-tensor (bits, group size) under four terms together: KL, measured kernel latency per format, stored size and physical memory. Group size 32, 64 and 128 is a dimension next to
  bits, and gate/up may differ from down. Until the per-format latency table exists (measured on v0.8.5 by the profiling work), the stage 0 probes stand in for it;
  once it exists it replaces them, and no format outside the compatibility table is searched.
- **Pareto, not nominal bits.** Plans are compared on the frontier of KL against stored bytes (and against bytes read per token and measured decode ratio where measured), at equal
  storage budget, with our oQ4e as the baseline point (the published builds are not scored here and are not on this plot; earlier recorded rows may be cited in prose). A "5-bit plan" and a "4-bit group-32 plan" of equal bytes are compared at that byte count.
- **Data roles.** Seed 0 is early screening only. Plans are chosen on the selection set defined by the evaluation line (disjoint from calibration and final), with full-vocabulary
  KL next to the top-64-plus-tail lower bound, each labelled. The final set is never used here. Seeds 0 and 1 have both been used to compare builds, so neither
  is untouched; seed 1 below is a replication check on the finalists, not a held-out final set.
- **Additivity.** Single-tensor-group sensitivities may not add. Before an allocator's prediction is trusted, at least one combined plan (the two or three best factors together) is built and scored, and
  its measured KL is compared with the sum of the single-factor differences; the disagreement is reported. If it exceeds half of the predicted gain, allocation proceeds by measured greedy
  steps (add one factor at a time, re-measure) and not by the additive model.
- **Reusable method.** Inputs: a BF16 source, a quantizer with a per-tensor plan override, a scoring corpus and its cached reference, and the kernel format table of the
  target runtime (a list of allowed bits, group sizes and gate/up/down constraints; the table above for this model). Steps: (1) enumerate quantized tensor groups from the checkpoint
  index; (2) assemble single-factor arms by tensor swap (`mixed_requant.py`; no model constants beyond a BF16-name rule); (3) score paired KL per arm; (4) rank factors by measured gain per stored
  byte and per measured latency; (5) compose, check additivity, rebuild finalists in full. No framework: scripts and this file.
- **Stopping.** As PROGRAM.md: stop after two consecutive rounds whose best plan improves neither KL by 3% nor decode speed by 2% over the best so far. The number of plans tried is reported.

## Selection rule

- Screening and choice both use the selection set defined by the evaluation line (400 sequences of 512 tokens, five categories; full-vocabulary KL, a score takes about 270 s), which makes the old seed 0 screening
  unnecessary; seed 0 is not scored in this line. Its resolution is about 3.4% relative (paired), so smaller differences are noise and are not selected on. Because every arm is scored on the one set, the number of arms
  scored on it is reported and the finalists are re-scored on seed 1 as a replication check (top-64 lower bound, labelled); seed 1 does not choose or tune. The final set is never used.
- KL is the top-64 plus tail-bucket KL of `tools/quant_kl` on 64 sequences of 512 tokens, per-sequence output, paired against the oQ4e arm by bootstrap over sequences
  (10,000 draws, 95% percentile intervals), the same procedure as [`FINDINGS.md`](FINDINGS.md) section 1.
- A factor is kept when its seed 0 paired KL difference to oQ4e has an upper bound below -0.0005. A take-away arm is kept when its lower bound is below +0.0005
  per 1 GB saved. Anything between is reported as not separated and is not used.
- The number of plans scored on seed 0 is capped at 16 KL-scored arms including the oQ4e control on the selection set (the stage 0 speed probes are not KL arms, except head8 and head4 if they go forward), and is reported in the findings as the count tried. Selection among
  tried arms is on seed 0 and its optimism is the reason seed 1 exists.

## Kill criteria

1. After stage 1: no raising factor has an upper bound below -0.0005 on seed 0, or the best combination within the larger track's budget is not below our oQ4e's KL by the 3% of the stopping rule: stop, report the negative, no speed run.
2. A candidate is released to the deciding speed run only if on seed 0 and then seed 1 its KL is below our oQ4e's with an interval excluding zero,
   and its stored size is inside its track's budget.
3. The deciding run (matched in time, same MTP head, unmodified v0.8.5, depth 2 and MTP off): the candidate is not slower than oQ4e by more than 3% (lower bound of the
   paired ratio at least 0.97, the threshold used in [`FINDINGS.md`](FINDINGS.md) section 8). A plan that is better on KL and slower than that is a quality-tier
   result, not a speed advantage, and is reported as such.
4. Capability: no regression on the existing eval items beyond their Wilson intervals; "no difference detected" is not stated as parity.

## Not established going in

Whether any of these steps moves KL by more than the sequence-to-sequence noise (the oQ4h-hc8 to oQ4e difference is 0.002 with an interval of about 0.0013 wide); whether the
oQe code refinement makes expert tensors depend on other layers' bit widths (a donor tensor swapped into the base is then an approximation, and the final candidates are
full builds for that reason); whether speed follows bytes at all on this path.

## Recorded before scoring (Observed)

- Reproduction check of the round-to-nearest groups against our oQ4e (`mixed_requant.py --check`): `lm_head` (6-bit g64) and PLE shards 0 and 57 (4-bit g32) are not bit-identical to
  `mx.quantize` from BF16: 98.7% (`lm_head`) and 98.6% (both shards) of codes equal, and the relative reconstruction error is equal to four digits (`lm_head` 0.022952 round-to-nearest against 0.022954 in oQ4e; shard 0
  0.082092 against 0.082093; shard 57 0.082090 against 0.082091). The groups are round-to-nearest-equivalent, not bit-identical, so their arms are read against oQ4e unchanged, and an arm that re-quantizes them
  changes about 1.3% of their codes even at the base precision. That is a floor on what "no change" means for them. Not established: why the codes differ (rounding of scales on a different device is a candidate).
- Token-window overlap (`mixed_overlap.py`, 32-token windows, stride 1) between 1,136,018 calibration tokens (989,754 distinct windows; the quantizer's calibration and refinement texts) and the scoring corpora: seed 0 and
  seed 1, 0 of 7,696 windows per category in every category (code, tool JSON, prose, wikitext), no sequence shares a window. The selection set is checked the same way before its first use.
