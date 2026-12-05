# Can DWQ (distilled weight quantization) run on Qwen4-35B-A3B here?

Written 2026-12-06. **Status: static findings plus one reduced training run (one layer). The full-scale run did not complete.** Survey item 6 in [`survey.md`](survey.md), question 1.

## Verdict

- **No-go as a drop-in:** `mlx_lm.dwq` cannot load this model, and the served forward has no vjp (items 1 and 4 below).
- **Go as a bounded port, for the affine student (oQ4e) only:** with the fused kernels switched off, a training step
  runs on this machine (Observed, below). oQh is a separate and larger port (item 5).
- **Full scale was not shown to fit.** The run with all 120 expert modules trainable was killed (rc 137, SIGKILL)
  about 40 s after "modules unfrozen 120", before its first step, while the machine held about 28 GB of swap and
  other jobs. The cause is **not established**: memory pressure is the likely reading, but nothing here isolated it
  from an outside kill. The derived arithmetic below says the job alone should fit; that is untested.

## Measured: one layer

`scripts/dwq_probe.py --layer 20` on oQ4e (affine, loaded through mlx-vlm), the 3 expert SwitchLinears of layer 20
trainable (about 25M scale and bias elements), gradient checkpointing, one sequence of 512 tokens per step, loss the
top-64 KL against the cached BF16 reference, fused HC and attention kernels switched off. Rows:
[`data/raw/dwq/one-layer-oq4e.jsonl`](data/raw/dwq/one-layer-oq4e.jsonl).

| step | fwd+bwd | peak (MLX counter) |
|---:|---:|---:|
| 0 | 29.0 s | 23.78 GiB |
| 1 | 5.1 s | 23.95 GiB |
| 2 | 2.1 s | 23.95 GiB |

**Observed:** peak 23.95 GiB; 19.98 GiB stays resident (the student's weights). Step 0 includes loading weights
lazily from disk; steps 1 to 2 are still settling, so 2.1 s is one sample, not a rate. The sparse QSA kernel was
also replaced by the dense masked path for this run, so the forward is not the served forward.

## Extrapolation to all 120 modules (Derived, none of it measured)

- **Memory:** per trainable element, float32 parameter (4 B) + gradient (4 B) + two Adam moments (8 B) = 16 B.
  1.007B elements is about 15.0 GiB, against about 0.4 GiB in the one-layer run. So peak is about
  23.95 - 0.4 + 15.0 = **about 38.6 GiB**, under the 51 GiB target, plus whatever the backward pass through 40
  layers (instead of 20) adds in activations, which the run did not measure.
- **Step time:** the one-layer step backpropagates through layers 20 to 39 only. A full step goes through all 40, so
  roughly 2 to 4 s per 512 tokens, from one settling sample.
- **Full run:** `mlx_lm.dwq`'s defaults are 2,048 samples of up to 1,025 tokens, about 2.1M tokens or about 4,100
  steps of 512 tokens: roughly **2.3 to 4.6 h of training**. Teacher targets for the same tokens at the cache
  build's rate (32,704 tokens in 144 s) take about 2.6 h. Total about 5 to 7 h plus building a separate training
  corpus, below the survey's 10 to 20 h guess, and none of it measured end to end.

## What was read and tried

Labels follow [`EVIDENCE.md`](../../EVIDENCE.md). "Observed" here means read from the installed code or printed by a
run in this session.

1. **`mlx_lm` has no `qwen4` model class** (Observed: the installed `mlx_lm.models` lists qwen2, qwen3, qwen3_5,
   qwen3_next and their MoE and VL variants, no Qwen4). `mlx_lm.dwq` loads through `mlx_lm.load`, so it cannot open
   the checkpoint. The student has to be loaded through `mlx-vlm` (`qwen4_exp`), as `tools/quant_kl` does, and the
   DWQ loop rewritten around it.
2. **What `mlx_lm.dwq` trains** (Observed, source): `scales` and `biases` of modules that are affine **and** below
   8 bits; everything else stays frozen. Parameters are accumulated in float32 with Adam, cast to bf16 in the
   forward. On oQ4e that rule selects only the **120 routed-expert `QuantizedSwitchLinear` modules** (4-bit,
   group 64, 1.007B scale and bias elements). The 8-bit trunk (GDN, attention, HC, shared expert) and the 6-bit
   `lm_head` would not be tuned unless the rule is widened.
3. **MLX can differentiate scales and biases** (Observed, [`scripts/dwq_grad_probe.py`](scripts/dwq_grad_probe.py),
   tiny shapes): the loss gradient with respect to `scales`/`biases` is finite and non-zero through a
   `QuantizedLinear` and through a `QuantizedSwitchLinear` (`gather_qmm`). That is a property of the primitives,
   not a result about Qwen4.
4. **The served Qwen4 forward is not differentiable as shipped** (Observed). Its first backward attempt failed with
   `[Primitive::vjp] Not implemented for CustomKernel`. The oMLX vendored `qwen4_exp` module routes through
   `mx.fast.metal_kernel` code with no vjp: the fused HC projection (`hc_fused`), the fused attention
   prep/SDPA (`attn_fused`), gated-delta and sparse QSA kernels, and the PLE shard gather. Training needs each of
   them replaced by the plain-MLX path, which exists for most of them because the same code serves the
   non-fused cases.
5. **oQh layers cannot be tuned as shipped** (Observed, code read). oQh stores group scales and biases as
   `oqh_scales` / `oqh_biases` in a rotated basis, not as `.scales` / `.biases`, so the stock rule does not
   see them, and their activations are rotated by custom kernels (`rotate`, the producer-fused Hadamard
   norms) that have no vjp. The `gather_qmm` that consumes the scales is differentiable, so a port is possible,
   but it needs a differentiable Hadamard rotation and producer fusion switched off. This is why the student
   considered here is oQ4e (affine), not oQ4h-hc8.
6. **Teacher targets exist already**: the BF16 `quant_kl` cache holds top-64 log-probabilities for 64 sequences of
   512 tokens (32,704 positions). `mlx_lm.dwq` stores top-1024. Top-64 is enough to compute a top-k KL.
   **Caveat that matters for grading:** that cache is also the corpus `quant_kl` scores on. Training against it and
   then reporting `quant_kl` KL would grade the model on its training data. A DWQ result needs a separate
   training corpus and the cache kept as held-out.

## Not established

- That all 120 expert modules train within memory here. The full attempt died before a step; the cause is unknown.
- That the plain-MLX replacements give the served forward's numbers. The student tuned must be the student served;
  that needs a logit comparison between the two paths.
- Whether DWQ lowers KL at all (survey question 2). The loss rose slightly across the three steps
  (0.00761, 0.00793, 0.00829), but each step used a different sequence, so that is not a trend.
