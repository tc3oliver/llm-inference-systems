# Does a fused routed-decode path close oQ4h-hc8's decode gap?

Written 2026-12-05, before any served run of the patched build.

## Question

`decode-fusion-control.md` found that most of the oQ4e-to-oQ4h-hc8 decode gap is oMLX's
routed-decode fusion, which grouped oQh layers skip. A change in the oMLX fork, branch
`perf/qwen4-oqh-routed-decode` (commit `fc488a1d` on oMLX 46a31ded), gives those layers a
fused one-token path. It rotates the input once, then runs a fused gate/up pair kernel
reading the oQh scales (the kernel oMLX PR #5797 added for Hy4), SwiGLU with the down
rotation, and the existing down-and-combine kernel. That is 4 expert launches instead of 5.
The shared expert stays unfused. Its tests show the fused output bit-identical to the
composed one, and 64 greedy tokens on the real checkpoint match with the change on and
off (Observed, fork tests). Timed alone, one layer's MoE block drops from 238-267 µs to
221-238 µs (Measured in-process, three layers).

## Arms

Two server builds, same machine, same research base:

- **stock**: oMLX 46a31ded with the two local quantizer patches, as every earlier run.
- **patched**: the same plus `fc488a1d`.

oQ4h-hc8 and oQ4e run on both builds. Workload and settings are
`config/04-model-pair-grid.yaml` (1K/8K/32K, cold, MTP off, offload off, thinking off).
There are three rounds, and the build order alternates each round. The build is written
into `model_revision` (`-oqh-fused`), and `server_git_sha` names the commit.

## Reading the result

The gap is stock oQ4e decode minus stock oQ4h-hc8 decode, by median, at each length.

- Patched oQ4h-hc8 is at least 5% faster than stock at 1K and at 8K: the change is worth
  sending upstream. Its effect is reported as the share of the gap it closes.
- Under 5% at either length: report it, and do not open the upstream PR on speed grounds.
- oQ4e moves by more than 3% between builds: the change, or the build switch, disturbs a
  format it should not touch, and the run does not answer the question.

Output identity on the server is checked too: with temperature 0 and the same seed, the
two builds' completions should agree. The run records keep no completion text, so the
check reports only whether the output token counts and finish reasons match. Text
identity rests on the in-process check above.

## Changes

None yet.
