# Profile plan: where does oQ4h-hc8 lose decode time to oQ4e?

Written 2026-12-10, before any profile run. Labels follow [`EVIDENCE.md`](../../EVIDENCE.md). The gap and its history are in
[`decode-gap.md`](decode-gap.md) and, for the official model, in `../qwen4-mac/oqh-residual-gap.md`.

## Question

On upstream oMLX `546aa681` with MTP off, at about 1K tokens of prompt, oQ4h-hc8 decodes at 98.5 tok/s and oQ4e at
117.7 (`data/mtp-confirm-stock.jsonl`): 1.65 ms per step (Derived). With the fused expert path of
[#5998](https://github.com/jundot/omlx/pull/5998), open at the time of writing, the gap is 0.42 ms per step
(`data/mtp-confirm.jsonl`). Which part of the execution path carries each of these: kernel time, the number of launches
and the gaps between them, memory bandwidth, or host-side work?

## What the source says that matters (read, not measured)

Read at `546aa681` and at v0.8.5 (`318f6c65`). Between the two, `omlx/oqh/` is unchanged; `qwen35_moe_routed_decode.py`
gains 362 lines and the Qwen4 vendored model gains about 2,900 lines (`hc_fused`, `qsa_fast`, `language`), so the dense
side of the step differs between the releases and numbers from one are not numbers for the other.

- oQ4e: the routed-decode plan folds the router top-k, the shared expert and its gate into two launches (3 with the
  router gemv).
- oQh on stock: `_build_plan` rejects `OqhAffineSwitchLinear`, so the block runs the composed router fallback plus
  `_FusedSwitchGLU`: rotation, paired gate/up `gather_qmm`, `act_pair_had`/`act_split_had`, down `gather_qmm`, and the
  shared expert as separate small launches (about 14 launches per block by code reading).
- oQh with #5998: shared expert composed, router gemv, `softmax_topk_row`, input rotation, paired gate/up kernel,
  `act_split_had`, down-and-combine (about 11 launches per block).
- Format differences that exist independently of launch structure: group 128 against 64, the input rotation, a 5-bit
  `down_proj` in 29 of 40 layers (affine 4-bit elsewhere), scales and biases stored under other names.

Every launch count above is **Inferred** until a trace confirms it.

## Hypotheses

Each hypothesis names the measurement and the result that refutes it. Quantities are per decode step unless stated.

| id | hypothesis | measurement | refuted if |
|---|---|---|---|
| H1 | Missing fusion: oQh on stock runs a composed block that oQ4e does not (about 1.0 ms of the 1.65 ms by earlier work) | GPU-side time and launch count of one MoE block per arm, stock oQh against stock oQ4e; then #5998 against stock | the oQh stock step has no more launches or GPU-busy time per block than oQ4e |
| H2 | Launch count and dependency gaps: the oQh step has more encoders and more idle GPU time between them | from a Metal System Trace of the served process: encoder count per step, and step wall time minus the union of kernel intervals | encoder counts per step differ by under 5% and idle time per step differs by under 0.05 ms |
| H3 | Kernel time: specific oQh kernels (paired gate/up, `act_split_had`, rotation, 5-bit down) are slower than the oQ4e kernels they replace | per-kernel GPU duration summed per kernel name per step | the sum of kernel durations for the MoE block is within 0.05 ms per step of oQ4e's once launch counts are matched |
| H3a | the rotation and `act_split_had` kernels are a term | their summed duration per step | under 0.02 ms per step |
| H3b | the 5-bit `down_proj` is slower per byte than the 4-bit one | duration of the down kernel in the 29 five-bit layers against the 11 four-bit layers of the same checkpoint, in the same trace, with bytes per call | duration per byte of the two is within 5% |
| H4 | Memory bandwidth: oQh reads more bytes or reads them less efficiently | achieved bytes per second of the expert kernels (header-derived bytes over the traced duration), against the same for oQ4e | achieved bandwidth within 5% and bytes already within 0.03% (`data/decode-gap-bytes.json`) |
| H5 | Host side: building the graph, or a synchronisation, makes the step longer than its GPU work | host time to build one step's graph (`async_eval` call time) against GPU step time; any wait between steps in the trace | graph build time is under half of the step time in both arms, and the idle GPU time of H2 is under 0.05 ms |
| H6 | Something outside the MoE block (attention, GDN, hyper-connection) differs between the arms | the same per-kernel table for the non-MoE kernels | those kernels sum to within 0.05 ms per step between arms. The format says they should not differ, so a difference is a finding |

## Method

Cheapest first; a tool that cannot resolve the quantity is abandoned and said so.

1. **Metal System Trace through `xctrace`**, launched on a server process of my own on a loopback port, recording a short
   decode window (tens of tokens, MTP off). It needs no security change if `xctrace record --launch` works from this
   session. Checked first on a toy script; if the GPU intervals carry no kernel names, or the trace cannot be exported
   from here, step 2 replaces it.
2. **In-process timing of real steps** with real weights (`scripts/profile_*`): one decode step as the served path runs it,
   with `async_eval` and a final `eval`, graph build time measured separately; then the same with one factor changed at a
   time where it can be changed without a new checkpoint (routed-decode plan on or off, via the existing hook; the
   4-bit and 5-bit layers of the same checkpoint).
3. Arms: oQ4e stock, oQ4h-hc8 stock, oQ4h-hc8 with #5998 (applied to a copy of `546aa681`), same prompt, same machine
   state, arm order rotated, all under the shared GPU lock.

## Validity checks, applied before any term is read

The earlier block-timing experiment (E2) failed because its method did not reproduce effects already measured in
serving, its chains were unstable and one reference arm silently ran a different path. Therefore:

- **Terms must add up.** Per arm, the sum of per-kernel durations plus idle time must equal the step wall time within 5%,
  and the traced step time must match the served decode step time (1000 / decode tok/s) within 5%. Otherwise the trace
  is not the served step and nothing is read.
- **Known effects reproduced.** The trace must show the stock-to-#5998 difference for oQh at 1.0 ms within 0.3 ms, and the
  oQ4e fused-against-composed difference seen in `../qwen4-mac/decode-fusion-control.md` (about 1.4 ms at 1K).
- **Paths engaged.** The log line of the fused path must appear in the arms that need it, and the launch count must show
  it; an arm that did not engage its plan is discarded, not reported.
- **Repeat stability.** At least three traced windows per arm; if their step times differ by more than 3% the window is
  too noisy for a 0.4 ms term.
- **Observer effect.** Tracing slows or reorders work. Untraced step time of the same process is compared with traced
  step time; a difference above 5% means terms are reported as shares of the traced step only.

## Reading rule

Terms are reported in ms per step as arm minus arm, with the share of the gap each explains. A hypothesis is supported only
when its own measurement shows the term and the term, added to the others, accounts for at least 80% of the gap; what is
left is reported as unexplained, not allocated. Each term is then sorted into: removable by the runtime, removable by a
different checkpoint plan on an unmodified runtime (for example a `down_proj` bit plan), or neither.

## Not claimed in advance

That the trace resolves a 0.4 ms difference out of an 8.5 ms step; that tracing leaves GPU timing unchanged; that numbers
from `546aa681` hold on v0.8.5 (the dense side of the step differs, see above). The runs use the dsif2012 oQ4e build and
our oQ4h-hc8 build, one prompt shape, one machine.
