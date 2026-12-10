# Mixed precision on the oQ4e path: plan, written before any scoring

Written 2026-12-11, before the first scoring run of this experiment. Labels follow [`EVIDENCE.md`](../../EVIDENCE.md). Hardware class
apple-m4max, 64 GB. Runtime under test: unmodified oMLX v0.8.5 (stable release, upstream `318f6c65`). The BF16 source is the only
quantization input; nothing is quantized from quantized weights.

## Question

Can a per-tensor bit plan for the uncensored Qwen4-35B-A3B keep oQ4e's fused execution path and still beat the existing 4-bit builds on
quality, on speed, or on both, on an unmodified release? Existing builds only compare formats; this asks which tensors deserve more
bits and which can give some back.

## What the runtime allows (Observed, v0.8.5 source, desk reading; no model was loaded for it)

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

Base: published oQ4e bytes for the sensitivity stage (backbone KL does not depend on the MTP head, and the in-house oQ4e rebuild with the new head
replaces it for the final candidates). Every changed tensor is quantized from the BF16 source by the same quantizer as the base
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

Expert donor tensors come from donor builds of the quantizer with a per-tensor plan override (so they carry the same imatrix weighting as the base);
PLE and `lm_head` are plain round-to-nearest in the quantizer, and the assembly script's reproduction check (requantize the base bit width from BF16, compare with the
base tensor) must pass before any such arm is read. If it does not pass, that arm is void.

Stage 2 (only for a stage 1 factor that passes the keep rule): the same change restricted to four contiguous layer blocks (0-9, 10-19, 20-29, 30-39),
then, where a block separates from the others, to single layers inside it. A cheap weighted-error proxy from BF16, the imatrix and the donor tensors
may rank layers, and is accepted as a ranking only if its order agrees with the measured block order; it never replaces a KL measurement.

Stage 3: compose the passing factors under a size cap of +3% of oQ4e (about +1.05 GB) and fill it greedily by measured KL gain per stored MB, with take-away arms
(g128 or 3-bit in the lowest-gain layers, where measured) used to buy back size. At most two composites go forward.

## Selection rule

- Seed 0 only for every choice. Seed 1 (held-out) is scored once, for the final one or two candidates, and is not used to choose or to tune.
- KL is the top-64 plus tail-bucket KL of `tools/quant_kl` on 64 sequences of 512 tokens, per-sequence output, paired against the oQ4e arm by bootstrap over sequences
  (10,000 draws, 95% percentile intervals), the same procedure as [`FINDINGS.md`](FINDINGS.md) section 1.
- A factor is kept when its seed 0 paired KL difference to oQ4e has an upper bound below -0.0005. A take-away arm is kept when its lower bound is below +0.0005
  per 1 GB saved. Anything between is reported as not separated and is not used.
- The number of plans scored on seed 0 is capped at 16 arms including the oQ4e control, and is reported in the findings as the count tried. Selection among
  tried arms is on seed 0 and its optimism is the reason seed 1 exists.

## Kill criteria

1. After stage 1: no raising factor has an upper bound below -0.0005 on seed 0, or the best combination within the +3% cap is not below oQ4h-hc8's existing seed 0 KL
   (0.02582): stop, report the negative, no speed run.
2. A candidate is released to the deciding speed run only if on seed 0 and then seed 1 its KL is below oQ4e's with an interval excluding zero and not above oQ4h-hc8's,
   and its stored size is within +3% of oQ4e.
3. The deciding run (matched in time, same MTP head, unmodified v0.8.5, depth 2 and MTP off): the candidate is not slower than oQ4e by more than 3% (lower bound of the
   paired ratio at least 0.97, the threshold used in [`FINDINGS.md`](FINDINGS.md) section 8). A plan that is better on KL and slower than that is a quality-tier
   result, not a speed advantage, and is reported as such.
4. Capability: no regression on the existing eval items beyond their Wilson intervals; "no difference detected" is not stated as parity.

## Not established going in

Whether any of these steps moves KL by more than the sequence-to-sequence noise (the oQ4h-hc8 to oQ4e difference is 0.002 with an interval of about 0.0013 wide); whether the
oQe code refinement makes expert tensors depend on other layers' bit widths (a donor tensor swapped into the base is then an approximation, and the final candidates are
full builds for that reason); whether speed follows bytes at all on this path.
