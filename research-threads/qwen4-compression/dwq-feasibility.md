# Can DWQ (distilled weight quantization) run on Qwen4-35B-A3B here?

Written 2026-12-06. **Status: static findings only; the tiny training run that would give peak memory and step time
has not produced a number yet (see "Not established").** Survey item 6 in [`survey.md`](survey.md), question 1.

## Verdict so far: no-go as a drop-in, open as a port

`mlx_lm.dwq` cannot be pointed at this model. A port is needed, and its size is bounded below by the list here.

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

- Peak memory and step time of one backward step on oQ4e with the 120 expert modules trainable. A probe for it
  exists and was queued; it has not run to a step yet. Arithmetic for context, **Derived**: float32 copies of
  1.007B scale and bias elements are 4.0 GB, Adam moments 8.1 GB, gradients 4.0 GB, on top of about 20 GB of
  student weights, before activations.
- Whether the plain-MLX replacements give the same forward as the fused kernels (they must, for the student
  being tuned to be the student that is served).
- Whether DWQ lowers KL at all (survey question 2), and the cost of a full run.
