# Shared-expert block FP8 with AITER shared-expert fusion

Question: if only the shared expert of the official FP8 checkpoint is quantized to block FP8, so that
`VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1` can engage, what does it gain at decode, and does quality stay inside the
noise floor? Follows from [`moe-glue.md`](moe-glue.md): the flag is refused on the official checkpoint
because its shared expert is BF16 while the routed experts are FP8.

## Variant

Variant S = official checkpoint (revision `4d35041f`) with `mlp.shared_expert.{gate,up,down}_proj` on all 40 layers
converted to block FP8 [128,128] (`float8_e4m3fn`, `weight_scale_inv` = block amax / 448, round to nearest, no
calibration). Nothing else changed. Built by [`scripts/fusion/make_shared_fp8.py`](scripts/fusion/make_shared_fp8.py),
which reuses `make_fp8_trunk.py` unchanged with its target list narrowed. 120 tensors, 251.7 MB -> 125.9 MB
([`data/raw/shared-fp8/manifest.json`](data/raw/shared-fp8/manifest.json)); worst per-tensor relative RMSE 0.0265
(layer 16 `down_proj`). The other 28 shards are byte-identical copies.

**Observed:** the variant's server log with the flag on reads "AITER fused shared experts: enabled on MoE layer(s)
[0 .. 39]"; the official arm (flag off) log has no such line; with the flag on, `moe-glue.md` records the refusal.

## Speed (Measured)

One server per GPU, one server at a time, so absolute TPOT is valid (no co-resident partner).
Official = AITER on, flag off; variant = AITER on, flag on. Order A B A B A B, fresh server per round,
random 1024/256, median TPOT per round, 3 rounds
([`speed.csv`](data/raw/shared-fp8/speed.csv), [`speed-meta.jsonl`](data/raw/shared-fp8/speed-meta.jsonl)).
`max-num-seqs 64`; both arms use the same settings.

| concurrency | official TPOT ms (3 rounds) | variant TPOT ms (3 rounds) | median change | output tok/s official -> variant |
|---|---|---|---|---|
| 1 | 4.576 / 4.580 / 4.578 | 4.441 / 4.449 / 4.464 | **-2.8%** | 204.4 -> 211.8 |
| 8 | 8.276 / 8.218 / 8.192 | 7.996 / 7.910 / 7.970 | -3.0% | 868.7 -> 901.4 |
| 32 | 12.835 / 12.609 / 12.693 | 12.459 / 12.575 / 12.398 | -1.8% | 2144.5 -> 2195.0 |

The ranges do not overlap at c=1 and c=8; at c=32 they do (12.575 vs 12.609), so the c=32 gain is smaller than the
round-to-round spread suggests it can be resolved. MTP k=1 was **not run** (time); it is not established whether
the gain survives speculative decoding.

## Quality

- **KL vs official reference** (Measured, same instrument as `quality-instrument.md`, max_num_seqs=1, AITER on, flag
  on): mean KL_64 0.01858, top-1 agreement 0.9007 ([`kl.jsonl`](data/raw/shared-fp8/kl.jsonl)). Reference points from the
  same instrument: official with AITER on 0.0172 and with the flag (BF16 shared expert, no fusion) 0.01785
  (`data/raw/moe-glue/kl-aiter-fse.jsonl`); eager/graph/batch-composition floor 0.0148-0.0168. The variant is +0.0014
  over official-AITER, inside the spread of the floor arms. The reference is itself an official run in a different mode, so a
  large part of the number is the floor, not the quantization. It does not isolate the quantization effect.
- **GSM8K** (repo harness, n=400, seed 0, no-thinking, max_tokens 1024, greedy, one server at a time): official
  0.975 [0.955, 0.986], variant 0.9725 [0.951, 0.985]; discordant items 2 vs 1. Not distinguishable.
- **Seeded tool-call set** (n=200): official 0.865, variant 0.850; discordant 20 vs 17. CIs overlap widely. 37 of 200
  items differ between arms, which fits the known run-to-run nondeterminism of the AITER MoE backend, so this does not
  show a quantization effect either way ([`eval.jsonl`](data/raw/shared-fp8/eval.jsonl)).

Not established: any effect smaller than these CIs; long-context or thinking-mode quality; MTP acceptance.

## Release gate

The assignment's gate was c=1 gain >= 3% and quality within the floor. Quality is within the floor; the c=1 gain is
2.8%, **below the gate**. Not a line-B release candidate on its own. c=8 reaches 3.0%. It could ride along with
another change that moves the same site (the c=1 gain is about the -3.7% seen in the co-resident pair, which was a
relative figure).

## Owner of `fillBufferUnAligned` (Observed)

The 215 us/step memset-like kernel from the decode profile is launched from inside each layer's `mlp.experts`
module: torch profiler with forward-hook `record_function` ranges around every submodule (eager, c=1, AITER on),
GPU kernel -> launching runtime call (correlation id) -> innermost enclosing range
([`fillbuffer-owner.txt`](data/raw/shared-fp8/fillbuffer-owner.txt)). 200 launches in the trace = 40 layers x 5 decode
steps, none elsewhere. By source, the candidate is `moe_buf.zero_()` in AITER `fused_moe` for the atomic GEMM2 path when
the sort block size is not 16 (`aiter/fused_moe.py`, two sites). **Inferred:** the trace attributes the kernel to the
module, not to that line; no control here disabled the zeroing. Removing it needs the sort to take the BM16 path
(which fuses zeroing) or a pre-zeroed output; that is a runtime change for the AITER/vLLM fork, not this repository.
The same trace shows the shared expert's non-GEMM work (act_and_mul plus two elementwise kernels per layer) inside
`mlp.shared_expert`, which fusion removes.

Trace command and hooks: `scripts/fusion/` (ranges script kept off-repo in the scratch area; the hook list is every
module up to four levels under `layers`).
