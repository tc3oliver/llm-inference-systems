# Is oQ4h-hc8's decode gap the skipped routed-decode fusion?

Written 2026-12-05, before any run of this control.

## Question

oQ4h-hc8 decodes 12% to 14% slower than oQ4e at matched settings
(`data/raw/pair-oq4h/`). Two mechanisms are on the table:

1. **Expert kernel.** Isolated, a grouped oQh `switch_mlp` call takes about 187 µs
   against about 175 µs for oQ4e's affine one (`data/profile/expert-microbench.jsonl`).
   Over 40 layers that is about 0.5 ms, 5% to 6% of an 8.5 to 9.9 ms step (Derived).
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

**2026-12-05, after the run.** The hook is now tracked as
`scripts/no-routed-decode/sitecustomize.py`, so the control can be reproduced; it reaches
the server through `PYTHONPATH` set in the launching shell (`scripts/fusion-control.sh`)
rather than through `harness.server --env`, which would have written a machine path into
the run records. It still edits nothing in oMLX. The server log of the off-mode processes
carries the hook's own line, `control: qwen35_moe_routed_decode disabled` (Observed).

## Result

Recorded 2026-12-05. Source: `data/raw/fusion-control/`, 9 rows per arm (three rounds of
1K/8K/32K, cold), all 256 output tokens, no reasoning tokens. Decode tok/s, median:

| arm | 1K | 8K | 32K |
|---|---|---|---|
| oQ4e, fused | 117.6 | 105.9 | 104.0 |
| oQ4e, routed-decode off | 103.5 | 94.9 | 92.3 |
| oQ4h-hc8, fused server | 100.6 | 92.7 | 91.4 |
| oQ4h-hc8, routed-decode-off server | 101.3 | 92.8 | 91.4 |

- **Measured.** Disabling the routed-decode fusion slows oQ4e by 12% at 1K and 10% to 11%
  at 8K and 32K. Prefill (TTFT) does not move.
- **Derived.** That recovers 83% of the oQ4e-to-oQ4h gap at 1K (14.1 of 17.0 tok/s), 83%
  at 8K (11.0 of 13.2) and 93% at 32K (11.7 of 12.6). That is above the two-thirds line,
  so by the reading rule, block fusion is the main cause.
- **Measured.** oQ4h-hc8 moves by at most 0.7% between the two server processes, inside
  the 3% neutrality check: the hook and the restart did not disturb it.
- **Derived.** The rest, 2.9 tok/s at 1K and under 1 tok/s at 32K, is the size of
  everything else together. That the slower grouped expert call measured in isolation is
  part of it is **Inferred**; no control here isolates it.
- **Not established.** That a fused path for grouped oQh would recover the same amount.
  The fused kernels already accept affine weights at group 32, 64 or 128 and 3 to 8 bits
  (`_quantized_ok`, read from code), so group 128 is not the barrier. What differs is
  that grouped oQh keeps its scales under other names and needs its input rotated first. Upstream, oMLX PR #5797 taught Hy4's fused decode kernel the oQh expert
  layout and reported 9% to 14% faster decode; that is a different model and kernel.

Next: make Qwen4's routed-decode plan accept grouped oQh experts, in the oMLX fork, and
measure it against this table.
