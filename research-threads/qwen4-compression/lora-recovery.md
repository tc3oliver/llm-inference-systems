# Could LoRA or QAT recovery lift oQ3.5h or oQ3.5h-hc8-ple2 at the same size?

**Status (2026-12-07): Closed on paper 2026-12-06, nothing run. The open diagnostic it names (plain-MLX against served forward) was taken up in [`dwq-diagnosis.md`](dwq-diagnosis.md); trained recovery on the trunk was not tried.**

Written 2026-12-06 as a paper check. Nothing was run on a GPU and no adapter was built. Everything below is read from the
oMLX research build (`46a31ded`) and from safetensors headers. Labels follow [`EVIDENCE.md`](../../EVIDENCE.md); here
"Inferred" means read from code and not executed.

## What an adapter can reach (Inferred, `omlx/lora_adapters.py`)

oMLX serves a LoRA adapter as a sidecar, set per model through `lora_adapter` (`omlx/model_settings.py:642`). Each
targeted projection is wrapped in `LoRALinear` (`omlx/lora_adapters.py:120-138`: `base(x)` plus `x @ lora_a.T @ lora_b`)
and the base weights are not changed. The module docstring (`:1-12`) gives the reason, that merging into quantized
weights would round most of the update away, and says only projections inside the decoder layers can be targeted.
`_NON_DECODER` (`:44`) excludes vision, audio and MTP paths. `_target` (`:415-426`) refuses MoE routers and experts
(`"Switch"` in the module type name, or a name in `_MOE_PROJECTIONS`, `:63`).

So routed experts, the PLE table, `lm_head` and embeddings cannot carry an adapter. What is reachable is the attention
q/k/v/o, GDN in_proj/out_proj and shared-expert projections of layers 2 to 39 (layers 0 and 1 cannot be trained,
[`dwq-feasibility.md`](dwq-feasibility.md)). Whether an adapter in layer 2 itself trains was not tested: layer 2 holds
the PLE block whose backward pass caused the kill, so a first attempt would start at layer 3.

## Byte shares (Derived)

Basis: `tools.optkit.adapter` on the published oQ4h-hc8 (35.18 GB stored, from shard headers), the same table as the
addendum in [`low-rank.md`](low-rank.md). The oQ3.5h and ple2 builds differ mainly in expert and table bits.

| group | GB | % of 35.18 GB |
|---|---:|---:|
| routed experts | 18.086 | 51.4 |
| PLE table | 12.823 | 36.4 |
| experts + PLE | 30.909 | 87.8 |
| `lm_head` | 0.413 | 1.2 |
| experts + PLE + `lm_head` | 31.322 | 89.0 |
| reachable trunk (GDN 1.076, attention 0.304 including the 0.014 indexer, shared expert 0.130; decoder layers only, the MTP head is not counted) | 1.510 | 4.3 |

The adapter cannot reach 87.8% of the bytes (89.0% with `lm_head`), which is where most quantization error sits. That
last clause is Inferred: no per-component error attribution was measured here.

## Why it would not ship as is

- **Speed (Inferred, not run).** The Qwen4 attention takes its fused projection path only if
  `all(isinstance(proj, nn.QuantizedLinear) for proj in projs)` (vendored `qwen4_exp/language.py:2903`, called from
  the gate at `:2360`, under `omlx/patches/mlx_vlm_qwen4_exp_compat/`). A `LoRALinear` is not a `QuantizedLinear`, so an
  adapted attention layer would fall back to the unfused path. The GDN projections were not read, and no speed pair
  was measured.
- **Merging back.** Merging into 8-bit weights and requantizing rounds the update away (the loader's own reason).
  Merging into BF16 keeps it but grows the trunk: 1.510 GB stored at 8-bit with a group-64 scale and bias (8.5 bits
  per weight) is about 1.42B weights, which are 2.84 GB in BF16, so about +1.3 GB if the whole reachable trunk were
  merged (Derived; fewer if only some projections are targeted). That breaks "same or smaller size".
- **Training on an oQh base.** oQh scales are in a rotated basis and the rotation kernels have no vjp
  ([`dwq-feasibility.md`](dwq-feasibility.md) item 5), so training through the experts needs a differentiable Hadamard
  port. The affine oQ4e student trains, but is not the production candidate.

## Verdict and open diagnostic

Closed on paper, nothing run. Not established: how much a trunk-only adapter could recover, and whether the plain-MLX
forward that training goes through matches the served forward. The second was a candidate cause of the DWQ result
([`dwq.md`](dwq.md), cause not established). It is the open diagnostic, not run: forward-only KL on a few held-out
sequences with the fused kernels off against on. A difference above 0.001 would mean a trained model is not the served
model.
