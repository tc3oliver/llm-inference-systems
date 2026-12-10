# Why oQ4e decodes faster than oQ4h here with MTP off

Desk analysis of tensor headers and configs, 2026-12-10. No model was loaded for it. Labels follow
[`EVIDENCE.md`](../../EVIDENCE.md). The runtime for every timing quoted is upstream `546aa681` plus
[#5998](https://github.com/jundot/omlx/pull/5998), which is open at the time of writing.

## The gap

**Measured.** With MTP off, oQ4e decodes faster than our oQ4h-hc8 build: in `data/mtp-multiprompt.jsonl` (40 generated
prompts, one run per prompt and arm) the medians are 117.4 and 111.8 tok/s. **Derived**
([`data/decode-gap-speed.json`](data/decode-gap-speed.json), `scripts/decode_gap_speed.py`, paired by prompt kind and
index): over all 40 prompts the median gap is 5.52 tok/s, or 0.419 ms per step. Over the 30 prompts where both runs
reach the full 256 output tokens it is 5.50 tok/s and 0.417 ms, so short outputs do not drive it. zviratko's oQ4h-mtp
(112.0) and our build with the source's own MTP head (111.8) sit with ours.

## Bytes do not explain it

Header-derived, [`data/decode-gap-bytes.json`](data/decode-gap-bytes.json) (regenerate with `scripts/tensor_bytes.py`).
MB; "active" is the MTP-off decode read: 8/256 of the routed experts plus every dense group.

| group | oQ4e (mlx-community, dsif2012) | oQ4h (ours, zviratko, published) |
|---|---|---|
| routed experts, stored | 18,119 | 18,086 |
| attention / GDN | 304 / 1,076 | 304 / 1,076 |
| hyper-connection (8-bit g64) | 365 | 365 |
| lm_head / router / shared expert | 413 / 42 / 130 | 413 / 42 / 130 |
| **active bytes per token** | **2,895.6** | **2,894.6** |

**Measured.** Every dense group is byte-identical between the formats, and the routed experts are 0.18% smaller in oQh.
**Derived.** The active read is 0.03% lower for oQh, so bandwidth predicts oQh marginally faster, not 5% slower. Routed
experts are about 20% of the active bytes; the dense groups, which have the same format in both, are about 80%.

## What differs in format

**Observed** (configs). oQ4e routed experts are affine 4-bit, group 64, in all 120 tensors. oQh routed experts are
Hadamard-rotated with group 128 and block 256: 4-bit for gate and up in all 40 layers, and for `down_proj` in 11 layers; 5-bit
for `down_proj` in 29. Our build, zviratko's and the published official-model build have the same plan tensor for tensor
count, so this is the oQh plan and not something our build introduced.

## It is the known residual

**Measured**, [`oqh-residual-gap.md`](../qwen4-mac/oqh-residual-gap.md): on the official model the same runtime leaves oQ4h-hc8
0.42 to 0.43 ms per step behind oQ4e at 1K, 8K and 32K. The 0.42 ms above is the same quantity on the uncensored
checkpoint (Derived, different prompts and harness). That thread closed without explaining it: the shared-expert fold
gained 0.0 to 1.2%, the top-k fold 1.1 to 1.5%, and its block-timing experiment failed its own validity check, so none of its
terms are used here.

## Not established

The residual is consistent with kernel work and launch structure and not bytes: the oQh decode path is read from source as
11 launches per MoE block against 3 for oQ4e, and the rotation and 5-bit unpack add ALU work. **Inferred**; no profile
resolves a launch at this scale and no control isolated it. Which of those terms carries the 0.42 ms is **Not established**.

## What could recover speed

- A `down_proj` bit-plan change moves KL, and no measurement supports a speed gain from it, so it is not proposed.
- Runtime side, not a new checkpoint: the top-k fold (1.1 to 1.5% measured on the official model) and oMLX's trellis format
  (oQh v2, [#6211](https://github.com/jundot/omlx/pull/6211), [#6266](https://github.com/jundot/omlx/pull/6266)). The v2
  figures in those pull requests are the author's, on other Macs, with an end-to-end gain of +0.7% for #6266 within
  spread, and the serving build cannot load v2; see [`survey.md`](survey.md).
