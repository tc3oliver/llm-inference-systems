# Is oQ4h-hc8's decode gap the skipped routed-decode fusion?

Written 2026-12-05, before any run of this control.

## Question

oQ4h-hc8 decodes 12% to 14% slower than oQ4e at matched settings
(`data/raw/pair-oq4h/`). Two mechanisms are on the table:

1. **Expert kernel.** Isolated, a grouped oQh `switch_mlp` call takes about 187 µs
   against about 175 µs for oQ4e's affine one (`data/profile/expert-microbench.jsonl`).
   Over 40 layers that is about 0.5 ms of a step near 8.5 ms, roughly 4% (Derived).
2. **Block fusion.** The served oMLX build wraps the Qwen MoE block with a routed-decode
   path that runs gate+up/SwiGLU and down/weighted-sum in two launches. Its eligibility
   check accepts only the exact stock `QuantizedSwitchLinear` class
   (`omlx/patches/qwen35_moe_routed_decode.py`, `_quantized_ok`), so the oQh subclasses
   fall back to the composed block (read from code, oMLX 46a31ded). A direct forward
   applies none of these engine patches, which fits the profiler finding that oQh is not
   slower there (`data/profile/*.json`).

## Arms

One server build and one oQ4e checkpoint, two server processes:

- **oQ4e, fused**: the served build as is.
- **oQ4e, routed-decode off**: the same build, with the patch module's own `_DISABLED`
  flag set at import by a `sitecustomize` hook outside every repository. The fused router
  stays on, so oQ4e then runs the composed block that oQh layers fall back to.
- **oQ4h-hc8** in both server processes, as a check that the hook does not touch it.

Workload and settings are `config/04-model-pair-grid.yaml` (1K/8K/32K, cold, MTP off,
offload off, thinking off). There are three rounds, and the server mode order
alternates each round, so every arm shares each stretch of machine time. The arm is
written into `model_revision` (`-routed-decode-off`).

## Reading the result

The gap is oQ4e fused decode minus oQ4h decode, at 1K and 8K, by median.

- oQ4e with routed-decode off recovers at least two thirds of the gap: block fusion is
  the main cause. The next step is to make the fused path accept grouped oQh in the
  oMLX fork, as an upstream PR.
- It recovers a third or less: the cause lies elsewhere, so the expert kernel and other
  per-step costs are next.
- Anything between: both mechanisms matter. Report it that way.
- oQ4h's decode differs by more than 3% between the two server processes: the hook
  or the restart is not neutral, and the run does not answer the question.

## Changes

None yet.
