# What is in the AITER-on `other` and `elementwise` decode buckets

**Status: attribution from the existing profile plus a source read; nothing new was run on a GPU. 2026-12-08.** Labels follow
[`EVIDENCE.md`](../../EVIDENCE.md). Data: [`data/raw/aiter-other/attribution.csv`](data/raw/aiter-other/attribution.csv), written by
[`scripts/aiter-other/attribute.py`](scripts/aiter-other/attribute.py) from `data/raw/profile/kernels-a{0,1}-mtp0.csv`.

Question: [`kernel-profile.md`](kernel-profile.md) says AITER on adds about 630 us per step to `other` at c=1 and that elementwise glue is
about 7%. What is in those two buckets, who launches each kernel, and what is left after the pages that already cover them?

## Result

Everything that AITER adds is already explained; the residual is small and AITER-independent.

- **The 630 us growth of `other` is two known items (Observed, sums over `decode:1`, MTP off).** `other` goes from 71 us (16 launches) to 701 us
  (136). The difference is `dynamic_per_group_scaled_quant` 418 us (80 launches: the two per_1x128 activation quants of each MoE layer,
  [`moe-router.md`](moe-router.md)) plus `fillBufferUnAligned` 215 us (40 launches: the split-K workspace memset,
  [`moe-memset.md`](moe-memset.md)). 418 + 215 = 633 us.
- **Elementwise with AITER on is 755 us and 168 launches (Observed). 569 us of it is the shared-expert glue** (sigmoid 206, activation 200, gate
  multiply 163; 120 launches), covered by [`moe-glue.md`](moe-glue.md). The flag that removes it refuses on the official FP8 checkpoint because the
  shared expert is BF16 there.
- **Residual, not covered elsewhere (Observed durations, Derived sums):**

| rank | what | owner (source read) | launches/step | trace us/step | share of 6405 us kernel time |
|---|---|---|---|---|---|
| 1 | model-runner step glue outside the layers: `copyBuffer`, `Fill`, `add`, `compare`, `index`, `arange`, `clamp`, `where`, `gather_block_tables`, `compute_slot_mappings`, `post_update`, `scatter_num_accepted`, `prepare_pos_seq_lens`, `indexSelect` | the V1 GPU model runner's input preparation and post-step bookkeeping (`vllm/v1/worker/gpu/`), 34 kernels before the first layer and 10 after the last | 44 | 161 | 2.5% |
| 2 | QSA indexer top-k `vllm::topKPerRowDecode` | `indexer_topk.py` (`per_row` backend, which `auto` picks on ROCm), once per QSA layer | 10 | 46 | 0.7% |
| 3 | QSA sparse-attention output zero, `FillFunctor<BFloat16>` | `output.zero_()` at the top of the QSA forward in `models/qwen4_exp/amd/qsa.py`, once per QSA layer | 10 | 46 | 0.7% |

  The three rows total 253 us, 3.9% of kernel time, over 64 launches.

## Why the profile overstates these (Derived from an Inferred scaling)

Every kernel in the residual sits at the tracer's duration floor of about 4 to 5 us (`kernel-profile.md`). `moe-router.md` measured the same
kinds of kernels as graph replays: the launch floor is 1.77 us and the per_1x128 quants are 1.96 and 2.03 us, against 5.2 us average in the
trace. Scaling the residual by that floor puts it at about 64 x 1.8 = 115 us, about 2.5% of the 4.58 ms c=1 TPOT. The step glue also runs
outside the CUDA graph, where launch gaps rather than kernel time may matter; this was not measured (**Not established**). The same scaling
puts the two AITER-added items at 80 x 2.0 + 40 x 2.0 = 240 us rather than 633 us, so the "630 us offset" in `kernel-profile.md` is
partly tracer time.

## Is a fused variant available on gfx942?

- **Row 1, step glue.** Nothing to enable: these are many unrelated one-line tensor operations in runner code, each with its own launch. The
  fix is to fold them into fewer kernels or into the captured graph, which is an upstream runner change (`vllm/v1/worker/gpu/`), not an AITER
  switch. Largest bound 2.5% of kernel time in the trace and about 1.7% to 2.5% of TPOT after scaling: below the 3% gate.
- **Row 2, indexer top-k.** vLLM's `sparse_indexer_topk_backend` offers `persistent`, `per_row`, `aiter` and others. `aiter` is documented as
  gfx950 only, so it is not an option on gfx942. The kernel is 10 launches; the bound is 0.7%.
- **Row 3, output zero.** The zero is there so padded rows of the output buffer stay finite. The sparse kernel overwrites the real rows, so a
  zero of only the padded tail would do the same job; at decode c=1 the tail is empty or tiny. Bound 0.7%. It is a one-line change in the
  runtime, not tested.
- **The two AITER-added items** have no existing fused variant for FP8 per_1x128 (`moe-router.md`) and no gain from dropping the split
  (`moe-memset.md`, F31).

## Decision

No candidate reaches the 3% gate, so no microbenchmark was run. Ranked by bound: step glue (2.5% in trace, about 1.7% scaled), indexer top-k
(0.7%), QSA output zero (0.7%). The largest lever on these buckets remains the shared-expert glue (569 us in the trace, a measured -3.7% with
the existing flag on an FP8-shared-expert checkpoint, `moe-glue.md`).

## Limits

- One profiled run per arm, 8 steps, MTP off; the arms are not matched in time (`kernel-profile.md`). The recipe-config traces of [`recipe-profile.md`](recipe-profile.md) were not folded in.
- The AITER-off arm's "step glue" rows in `attribution.csv` (124 launches) also contain the Triton MoE path's per-layer `Fill` and `copyBuffer`
  (84 launches), which the AITER-on arm does not have; compare on the AITER-on arm.
- Owners come from kernel names and the order in `chain-decode1-a0-mtp0.csv` plus reading the image's vLLM source (nightly `899943466f2d`). No
  stack trace attached Python frames to these kernels, so each owner is **Inferred** except the QSA output zero and the indexer top-k, whose
  call sites are in the source read above.
