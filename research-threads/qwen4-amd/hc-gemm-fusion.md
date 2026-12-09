# Fusing the HC down and up GEMMs into one launch on gfx942

Question: with AITER on, each hyper-connection site at decode runs two AITER FlyDSL kernels (`gr_skinny_down_hc4`,
`gr_skinny_up_hc4`, 78 sites, 156 launches per c=1 step, [`kernel-profile.md`](kernel-profile.md)). Can one
kernel do the whole site (combine, RMS, down + inject, SiLU, up, gated mean) and be faster, and does it cut launches?
Short answer: a single-launch prototype is correct but **not faster**; the reason is structural.

## Upstream state (checked 2026-12-07, by PR title and body only)

- ROCm/aiter #5913 (merged) is the two-stage kernel in use. #7714 (open) adds `hc_seam`, gfx950 only. #8506 (open) is a
  gfx1250 fusion of SiLU + up + gated mean. #9307 (open) ports the skinny path to gfx1201 and adds a one-launch persistent
  kernel; its body reports 22.6 us (two kernels) to 17.1 us (one launch) per layer on that card. vLLM main has
  `hc_up_gate_mix.cu` and `hc_down_silu.cu` for SM100 only (per the team lead). Nothing for gfx942.
- #9307's design is the starting point here: one launch of co-resident blocks, the down phase, an in-kernel exchange of the
  256-wide low-rank vector, then the up phase with its weight loads issued before the wait.

## Prototype

[`scripts/hc-fusion/hc_fused.hip`](scripts/hc-fusion/hc_fused.hip) (hipcc, gfx942, loaded with ctypes; **not integrated into
vLLM**, microbenchmark only). 130 blocks x 256 threads, shapes fixed to this model (hidden 8192 = 4 x 2048, low rank
256, 4 inject columns), M <= 4. Each of 128 blocks owns two rows of the folded down weight and 16 channels of every stream
of the up weight; two more blocks compute the four inject columns. Blocks recompute the combine and the per-stream RMS from
the inputs, so r2 and the RMS never round-trip. The low-rank vector crosses blocks through 4-byte words that hold a 16-bit
launch epoch next to a bf16 value (no atomic RMW, no fence, one load per word); the up weights and the phase-B inputs are
prefetched before the wait.

**Correctness (Measured):** equal to the AITER two-kernel op bit for bit at M = 1, 2, 3 (block input and injection; r2 differs
by 4.8e-7 at M = 4), and both sit at the same distance from an fp32 reference (0.0036 to 0.0041 on the block input)
([`correctness.txt`](data/raw/hc-gemm-fusion/correctness.txt)). Random bf16 inputs; not yet run inside the model.

## Speed (Measured, microbenchmark)

78 distinct weight sets (680 MB, cold caches), one CUDA graph of 78 chained sites, 20 replays, L2/MALL flushed between,
median per site ([`microbench.csv`](data/raw/hc-gemm-fusion/microbench.csv)):

| tokens | AITER two kernels | prototype, one launch |
|---|---|---|
| 1 | 10.19 us | 10.98 us |
| 2 | 12.31 us | 15.71 us |
| 4 | 14.49 us | 25.06 us |

The prototype is slower at every size. At M=1 the kernel itself (rocprofv3 duration) is 9.94 us median against
5.89 + 4.13 = 10.02 us for the pair, so the single launch saves the inter-kernel gap and nothing else
([`kernel-duration-m1.csv`](data/raw/hc-gemm-fusion/kernel-duration-m1.csv)). For M=2 and 4 the per-thread state grows (180 and
246 VGPRs, with spills at M=4) and it gets worse; it was not tuned.

## Why (Derived from the cut-down variants, each a separate build)

Kernel time at M=1, cumulative: loads only 4.0 to 4.5 us (all weights and inputs, trivial use), plus combine and per-thread
dots 5.85, plus block reduction 6.33, plus RMS scale and publish 6.89, plus waiting for the other 127 blocks and the up
phase 9.94. So:

- The load phase alone is about as long as the AITER down kernel (5.9 us in total). The two weights are 8.65 MB and cold, and
  the phase is latency- and fabric-bound (about 2 to 3 TB/s), not instruction-bound.
- The block-to-block exchange plus the up phase costs about 3 us. On MI300X the eight XCDs have separate L2s, so a handoff
  between blocks must go through memory: one store round trip plus one poll round trip. That is about the cost of the kernel
  boundary it replaces.
- Version history of the prototype: 19.8 us with one atomic counter (128 serialized atomics on one address, about 7 us to wake)
  and shuffle-based reductions (3 us); the epoch-word exchange and an LDS reduction took it to 9.9.

**Inferred, not isolated by a control:** the exchange cost is the cross-XCD memory path. A test that pins all blocks to one XCD
would check it, but one XCD cannot pull the weights fast enough, so it would not give a usable kernel either.

## What this means for the program

- **Launches:** the prototype would remove 78 launches per c=1 step (156 to 78 for the HC GEMMs), below the 100 target; the
  38 Triton pointwise launches (1.84 us each, `triton_poi_fused_add_qwen4_exp_hc_two_stage_combine_and_mix_1`) are a
  different consumer of the two-stage output and are not covered.
- **Time:** at best about 1 us per site (the launch gap) = about 80 us per step, under 2% of a 4.6 ms step, and only at M=1,
  before any integration cost. Not worth integrating in this form; **no end-to-end A/B was run**, because the isolated chain
  already loses.
- The earlier decision in [`hc-elementwise-fusion.md`](hc-elementwise-fusion.md) (no whole-site kernel) stands, now with a
  prototype behind it rather than only a byte bound.
- Where a gain could still be: lower the cold-weight load time rather than the launch count. The 8.65 MB per site is the
  floor of the phase; shrinking it (a lower-precision HC weight format) is a model question, not a kernel one. Not tried.

## Second design point: 260 blocks, one shared counter (Measured, negative)

A separate prototype, [`scripts/hc-gemm-fusion/hc_fused.cu`](scripts/hc-gemm-fusion/hc_fused.cu) (torch extension, harness
[`bench_hc.py`](scripts/hc-gemm-fusion/bench_hc.py)), tested whether more active CUs shorten the load phase. 260 blocks x 256
threads, one down row per block (256 low-rank + 4 inject), 8 channels of every stream in the up phase. Each low-rank block
publishes one bf16 value and arrives with a release fence plus one agent-scope atomic add on a single epoch counter;
thread 0 of every block polls it. The up rows are loaded before the wait. Rows 1, 2, 3, 4 and 8 are instantiated.
Data: [`single-launch-260block.jsonl`](data/raw/hc-gemm-fusion/single-launch-260block.jsonl).

- **Correctness (Measured):** the block input and injection are bitwise equal to the AITER op at 1, 2, 4 and 8 tokens. r2 is
  equal at 1, 2 and 8 tokens; at 4 the AITER op differs from the fp32 oracle by 1.2e-7 and this kernel does not. A
  2000-launch stress, alternating two inputs under a side-stream matmul, had 0 mismatches at every row count.
- **Speed (Measured), 80-site graph chain, us per site, two rounds per arm alternated in one process:**

  | tokens | AITER two kernels | 260-block single launch |
  |---|---|---|
  | 1 | 8.85 / 8.77 | 28.10 / 28.09 |
  | 2 | 10.84 / 10.80 | 28.53 / 28.52 |
  | 4 | 13.80 / 13.78 | 34.93 / 34.93 |
  | 8 | 19.67 / 19.63 | 48.01 / 48.00 |

  It is about 3x slower than the AITER pair, and much slower than the 130-block prototype above (10.98 us at 1 token).
- **Inferred, not isolated:** the arrival on one counter. 256 atomic adds to one address serialize across the eight
  XCDs, which matches the 130-block prototype's history (about 7 us to wake with 128 atomics on one address, before
  it moved to per-block epoch words). The table does not separate the arrival from the load phase, so whether 260
  blocks shorten the load phase is **not established**: the arrival cost hides it.
- The AITER pair measured 8.8 us here against 10.19 us in the table above. This harness does not flush L2 or MALL between
  replays (80 sites, 692 MB, cycle through the cache), so it may be somewhat warmer. Only the ratio within one
  harness is the claim.
- **Residency (Measured, occupancy API):** capacity is 2128, 1216, 608 and 304 blocks at 1, 2, 4 and 8 tokens, against a
  grid of 260. At 8 tokens the margin is one block per CU, so another kernel resident on the device could deadlock the
  epoch wait; a guard that falls back below the grid size is in the overlay draft, which was not run.

Decision: stopped under the pre-set rule (continue only at about 1.5 us per site better than AITER at 1 token). No vLLM
integration or e2e was run.

## Not established

- Whether a hand-tuned version could reach about 8.5 us (an estimate from the phase times above, not a measurement) and so win
  1.5 us per site; I judged it not worth the effort at about 2.5% of TPOT at best.
- Behavior inside the real decode graph, where neighbouring kernels may overlap the launch gap differently.
- M = 8 (outside the two-stage limit of 4).

Reproduce: build with the command in [`scripts/hc-fusion/run.sh`](scripts/hc-fusion/run.sh), then `run.sh hc_test.py` and
`run.sh hc_bench.py` under `gpu-lease run -n 1`. The per-variant durations came from `rocprofv3 --kernel-trace` over
`hc_bench.py` with `MS=1`.
