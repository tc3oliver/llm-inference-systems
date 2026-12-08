# optkit across architectures

What each `tools/optkit` tool supports per architecture, what was run, and what is null. Labels follow
[`EVIDENCE.md`](../EVIDENCE.md). Written 2026-12-07 for task T30. "Run" means run on a real local checkpoint;
"tested" means a unit test on a synthetic header, which is not a measurement.

Checkpoints used (all quantized; no BF16 copy of the non-Qwen4 models is local, so there is no reference for them):

| model_type | checkpoint | quantization | layers | MLP |
|---|---|---|---:|---|
| `qwen4_moe` | Qwen4-35B-A3B (BF16 and oQ4h-hc8) | oQ4h, ple2 variants | 40 | 256 routed experts, PLE |
| `qwen3_5_moe` | Qwen3.6-35B-A3B oQ6 with MTP | affine, 6-bit default, per-module overrides | 40 | 256 routed experts, shared expert |
| `qwen3_5` | Qwen3.8-27B oQ4e with MTP | affine, 4-bit default, per-module overrides | 64 | dense |
| `qwen3_5` | Qwen3.5-0.8B MLX 4-bit | affine 4-bit, one global setting | 24 | dense, tied head |

## What broke (Observed)

1. `adapter.breakdown` raised `KeyError` on `qwen3_5` and `qwen3_5_moe`: the registry held one architecture.
2. Dense MLP tensors (`mlp.{gate,up,down}_proj`) and the layer norms had no component, so they would have landed in
   `other`. Both now have one (`mlp`, `norm`).
3. A quantized checkpoint gave `params = null` for every component without a BF16 reference. The config states the bit
   width, per module for oQ builds, so the packed shape is now decoded with it. A tensor whose scales shape disagrees with
   the stated bits gives null, not a guess.
4. `prune_experts` crashed with a `KeyError` on a dense model; the four forward-pass tools would have failed deep inside
   a Qwen4-only loader. They now exit at once naming the tool and the model type.

## Capability table

| tool | needs | `qwen4_moe` | `qwen3_5_moe` | `qwen3_5` dense / 0.8B |
|---|---|---|---|---|
| `adapter` bytes by component | headers, config | run | run | run |
| `adapter` params, no reference | headers, config | run (matches the BF16 reference for every component but `ple`, which differs by one scalar, below) | run | run |
| `adapter` params with `--reference` | BF16 twin | run | not run (no BF16 twin local) | not run |
| `bit_alloc` options and allocate | adapter output, measured KL arms | run | works on any adapter output (not run: no KL arms exist) | same |
| `prune_experts` | headers, plan | run | tested on synthetic names; real checkpoint not run (no plan) | refuses: no routed experts |
| `topk_arm` | config | run | works by construction (`num_experts_per_tok` present); not run | fails with a bare KeyError (`num_experts_per_tok` absent) |
| `svd_spectrum` | BF16 safetensors | run | needs a BF16 checkpoint; not run | same; its PLE rows are Qwen4-only |
| `expert_stats`, `expert_saliency`, `expert_function` | forward on GPU | run | refuses (`require_arch`); loader is Qwen4-specific | n/a, no experts |
| `layer_sensitivity` | forward on GPU | run | loader written, not run (null) | run, both models (Observed, self-reference, below) |
| `expert_similarity` | BF16 safetensors | run | Qwen4 key names only; not run | n/a |
| `compare`, `kv_arms`, `vision_budget` | a running server | run | model-agnostic in code; not run | not run |
| `gdn_planner` | oMLX oQ planner | run | Qwen4 tensor names; not run | not run |

Per-component bytes (Observed, header data offsets) and params (Derived from config bit widths):

| checkpoint | total GB | largest components, share of bytes |
|---|---:|---|
| Qwen3.6-35B-A3B oQ6 | 30.1 | routed experts 86.9% (6.50 bits/param), vision 3.0%, GDN 2.8%, MTP 2.3% |
| Qwen3.8-27B oQ4e | 17.0 | dense MLP 58.5% (4.64), GDN 20.1% (4.90), attention 5.7%, vision 5.4%, embed and head 4.2% each |
| Qwen3.5-0.8B 4-bit | 0.63 | vision 32.2% (16 bits), MLP 23.8%, embed 22.9% (tied, no `lm_head` tensor), GDN 17.2% |
| Qwen4-35B-A3B oQ4h-hc8 | 35.2 | routed experts 51.4%, PLE 36.4% |

The `ple` mismatch in the Qwen4 cross-check is one parameter: the quantized checkpoint stores a scalar
`ngram_embedding.weight_scale` that the BF16 one does not. It is a real tensor, not a decoding error.

## Self-reference caches

`layer_sensitivity selfref` builds the reference cache from the model's own unablated forward, because no BF16 copy of the
non-Qwen4 models is local. KL against it is a layer ranking only: it measures how far an ablation moves this quantized
model's distribution, not its distance from BF16, and it is not comparable with BF16-referenced KL (Qwen4 rows).

## Forward-pass run on the dense Qwen3.5 family (Observed, self-reference KL: a layer ranking only)

- **0.8B, 4-bit, smoke.** `selfref` (4 sequences of 256 tokens, 1,020 positions) and `arm` ran. Skipping layer 3 (full
  attention) gives KL 0.137 and layer 2 (GDN) 0.306 against the model's own distribution. One run each, so a smoke test
  of the loader, not a sensitivity finding.
- **27B oQ4e, full `score`.** 64 layers, both variants, same 4-by-256 corpus, 129 rows, 531 s of scoring.
  Skipping a whole layer: least sensitive layers 16, 39, 13, 38 (KL 0.009 to 0.010), most sensitive layer 0 (8.30) then
  layer 63 (0.935). Zeroing only the MLP: least sensitive layers 13, 15, 12, 9 (0.005 to 0.007), most sensitive layer 63
  (0.508) then 62 (0.067). 1,020 positions from four sequences, so the small differences between the least sensitive
  layers are not resolved. Rows: `research-threads/qwen4-compression/data/raw/optkit-arch/`.
- **Not run:** `expert_stats` and the other MoE forward tools on `qwen3_5_moe`; they still refuse (null).

## Not established

- That the forward-pass tools work on `qwen3_5_moe` once their loader is generalized. No forward was run on any
  non-Qwen4 model, so every forward cell above is null, not "fails". The refusal is a guard against a known
  incompatible loader, not a measurement of the model.
- That `bit_alloc` predictions transfer: its additivity assumption is Inferred for Qwen4 and untested elsewhere.
- Params for the Qwen3.6 and Qwen3.8 oQ rows rest on the config's per-module bit widths agreeing with the scales shape;
  where they disagree the value is null. No row was null on these checkpoints.

## Cross-model recipe

1. `python -m tools.optkit.adapter DIR [--reference BF16_DIR] [--json]`. A new `model_type` is one
   `register(model_type, table)` call or one `ARCHS` entry: an ordered `(regex, component)` list, first match wins.
   An unknown type exits naming the registry. Check that `other` is empty before trusting the table.
2. Read the bytes-per-parameter column first. The component with the most bytes and the highest bits/param is where
   precision can be spent; on the three non-Qwen4 models that is routed experts, dense MLP, and the vision tower
   respectively.
3. For any change that moves stored bytes, build it as its own arm, score it with `tools/quant_kl`, and feed the
   measured KL file and the adapter byte difference to `bit_alloc options`. Quote an allocation only after it has been
   built and scored.
4. Forward-pass sensitivity tools need a loader per architecture before they run. Add the loader and a 0.8B smoke
   run first; extend `require_arch`'s allowed set only after that run exists.
