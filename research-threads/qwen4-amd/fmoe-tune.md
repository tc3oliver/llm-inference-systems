# MoE tuning on gfx942: Triton config and AITER fMoE rows

Status: running (2026-12-07). Results sections are filled in as runs finish; nothing below is a
result until its row exists in [`data/raw/fmoe-tune/`](data/raw/fmoe-tune/).

Qwen4-35B-A3B-FP8 runs its routed experts through one of two backends on MI300X, depending on
`VLLM_ROCM_USE_AITER` (F6, F7 in [`FINDINGS.md`](FINDINGS.md)):

- unset (the default): `TritonExperts`, which looks up
  `E=256,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json`. vLLM
  has no such file and falls back to its default tile config. **Observed** (startup log).
- `=1`: `AiterFp8BlockExperts`, which looks up AITER's tuned fMoE table. That table has no `gfx942`
  row for E256/top-8/I512. **Observed** ([`gap-feasibility.md`](gap-feasibility.md)).

This file has two arms, one per backend: tune the missing config, then A/B against the untuned
default on the same image.

## Setup

- Image `vllm/vllm-openai-rocm:qwen4-gfx942` (id `ef02453dcb40`). It is the `qwen4` image with
  vLLM's native extensions rebuilt for gfx942 from upstream `5aea30579` csrc
  ([`runtime/Dockerfile.gfx942`](runtime/Dockerfile.gfx942), F1). vLLM reports
  `0.35.0.dev0+g683f0b06219e`; torch `2.13.0+rocm10.0.0`, Triton `3.8.0`, AITER `0.1.29.post1`.
- One MI300X (gfx942, 304 CUs) per job. Each container gets only `/dev/kfd` plus that GPU's render
  and card nodes, so it cannot see any other GPU.
- Triton tuning uses `benchmarks/kernels/benchmark_moe.py` from the image, with two local patches:
  - `quant_dtype` uses the script's own `FP8_DTYPE` in place of the hardcoded
    `torch.float8_e4m3fn` (F8; the same change is open upstream as vllm#72285).
  - `Qwen4MoeForConditionalGeneration` is added to `get_model_params`, as on vLLM main since
    vllm#72143.

  The image has no `ray`, so a single-process stand-in replaces it. Settings: `--dtype fp8_w8a8`,
  block `[128,128]`, `--seed 0`, random weights, batch sizes 1 to 4096. Each batch size is a
  separate job, and the per-job JSONs are merged afterwards.

## Isolation incident (2026-12-07, 01:48 to about 02:12 UTC)

Three tuning jobs shared a GPU with another agent's vLLM serving benchmark.

- That agent's container mounted all of `/dev/dri` and selected its GPU with `HIP_VISIBLE_DEVICES`.
  Inside a container that sees every GPU, that index does not pick out the host GPU named on the
  lease, so its servers ran on host GPU 1 (from 01:51) and host GPU 5. **Observed** (the lead's
  reconstruction of the other agent's runs).
- This thread's jobs on those GPUs:
  - the AITER E257/top-9 tuner, on GPU 1 from 01:48 (already stopped for priority, no output kept);
  - Triton TP1 batch 3072, on GPU 1 from 02:07;
  - Triton TP1 batch 2048, on GPU 5 from 02:09.

  All three were killed, their logs were renamed `*.CONTAMINATED-gpu-shared.log`, and the two Triton
  jobs were re-queued. None of their timings is used anywhere.
- Triton TP1 batch 4096 (GPU 6, from 02:06) and the AITER E256/top-8 tuner (GPU 2, from 01:38) had
  no foreign process on their GPU in the first snapshot (about 02:12). They are sampled every
  15 s from then on (below).
  - Batch 4096 on GPU 6 is clean for 02:06 to 02:12 as well, though no sample covers that window.
    **Derived** from the container-to-GPU mapping. In that window only three containers mounted all
    of `/dev/dri`. Their `HIP_VISIBLE_DEVICES` 3, 7 and 0 resolved to host GPUs 1, 5 and 3. None
    resolved to host GPU 6.
  - The AITER tuner on GPU 2 is clean for 01:38 to 02:12, though no sample covers that window.
    **Derived** from the lease records and the HIP-to-host mapping.
    - The mapping sends HIP index 2 to host GPU 2.
    - Every HIP-selected container in this period came from a lease, and lease 2 belonged to this
      tuner for the whole window.
    - So no container could reach host GPU 2 through a lease. The remaining risk is a container
      started without a lease; none is known.
- From 02:12, every Triton job has an isolation guard:
  - Before the job starts, it waits until its GPU has under 1 GB of VRAM in use and no process
    from another container.
  - During the job, it samples `amd-smi process` every 15 s.
  - Any foreign process holding more than 256 MB marks the job `CONTAMINATED` in the job log.

  Only `CLEAN` jobs enter the merged config.

## Triton arm (AITER off)

Scope: TP1 only, which is `N=512`. The `N=256` MI300X file on vLLM main was tuned for DeepSeek-V3,
and Qwen4 at TP2 would also pick it. Replacing that file affects DeepSeek-V3 users, so it is left for
separate work.

Tuned batch sizes are 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048 and 4096; 1536
and 3072 are dropped.
- Cost is the reason. At these sizes the ROCm search space reaches about 7,280 configs, at roughly
  1.1 to 1.6 s each on one GPU, so each large size takes about 1.5 to 2.5 h. **Observed** (tuner
  progress).
- vLLM picks the nearest tuned key, so batches near 1536 or 3072 use a neighbouring entry. Whether
  that costs anything against a dedicated entry is **Not established**.

Logs and job order are in `queue/done.log` of the experiment directory. Bookkeeping events:
- 02:34:45: the queue watcher was stopped, and the bs2048 worker's lease ended with it.
- The bs2048 container kept running. It was re-leased on the same GPU about 20 s later, and its
  isolation sampling continues in a separate log. Those 20 s are an unleased, unsampled gap.

### The tuner aborts on one config from batch 16 up

Every TP1 job from batch 16 up was killed with exit code 134, as was batch 4096: batches 16, 24, 32,
48, 64 and 4096. **Observed** (job logs). The error was the same in all six jobs:
- `LLVM ERROR: Found 1 machine code errors`
- `*** Bad machine code: Virtual register defs don't dominate all uses. ***`
- function `fused_moe_kernel`, Triton `3.8.0`

The tuner walks its pruned search space in a fixed order. Replaying that order puts every crash on the
same config: `BLOCK_SIZE_M 128, BLOCK_SIZE_N 256, BLOCK_SIZE_K 32, GROUP_SIZE_M 1, num_warps 1`.
**Derived**. Batch 8's pruned space does contain it, and the batch 8 job finished. That is not
because the space skips the config: at M = 8 the kernel takes a different code path, and there the
config compiles (see the M = 8 pair below). Batches 1 to 4 do not contain it.

The tuner catches only `OutOfResources` and `RuntimeError`, so an LLVM abort ends the whole job and
loses every config it had already timed.

Batch 2048's log stops at config 1,534 of 7,280 with no error, at 02:34:42.
- That is the moment its worker was stopped along with the queue watcher. That killed the
  `docker run` client that captured the log. The container itself kept running until 03:44 and
  wrote no result.
- Whether it then hit the same abort is **Not established**, because its output after 02:34 was
  never captured.

The fix is a third local patch to the tuner (`BM_JOURNAL`):
- It journals each config's outcome as it finishes.
- After an abort, it restarts, replays the configs already timed, and skips the one that was being
  compiled when the process died. That config is recorded as `crashed`.
- The search space and the ranking are otherwise unchanged.

All jobs from batch 16 up were rerun from scratch with this patch, from 04:55 UTC.

### Compile-ahead (from 07:29 UTC, batches 512, 1024, 2048 and 4096)

The tuner was bound by Triton compiles, which run one after another. Sampled every 2 s, the tuning
GPUs sat idle most of the time.

A CPU-only pool now compiles upcoming configs into a Triton cache shared with the GPU worker:
- The pool runs in a container with no GPU device and `--network none`, as 10 processes of 6
  configs each. It stays up to 240 configs ahead of the worker's journal.
- It calls `triton.compile` on the exact inputs the worker recorded on its first compile
  (`BM_CAPTURE`). Only the tile constants and `num_warps` / `num_stages` / `waves_per_eu` change, and
  `BLOCK_SIZE_K` is clamped to the 128 quantization block as vLLM does.
- If a pool process aborts, the config it was compiling is recorded (`BM_PRECRASH`). The worker skips
  that config and journals it as `crashed`, without a restart.

The GPU worker times only the binaries it loads from that cache. They are the same compiled kernels
that the v2 path compiled in-process, so timings from the two paths are comparable. Only compile
placement changed.

Throughput on batch 4096 went from about 0.7 to 2.26 configs/s, measured over 280 s (3,434 to 4,066).
**Measured**. After the change the worker is GPU-bound: the pool stayed a full window ahead, and the
GPU showed 100% activity when sampled.

Moving each job onto this path restarted it on the same GPU, with the journal resuming. Each move
left the lease released for a few seconds.

### Abort census and the pruning rule (draft vllm#72424, open at the time of writing)

All 16 batch sizes finished at 08:45 UTC, each with exit 0 and CLEAN isolation. They merge into one
TP1 file with 16 keys (sha256 prefix `9d1b0024`).

**Aborting configs.**
- Across the 16 journals, 10 distinct configs aborted, every one with `BLOCK_SIZE_M 128,
  BLOCK_SIZE_N 256, num_warps 1`. They are `BLOCK_SIZE_K 32` with `waves_per_eu 1`, and
  `BLOCK_SIZE_K 64` with `waves_per_eu 0`, each at `GROUP_SIZE_M` 1, 4, 8, 16 and 32.
  **Observed** (journal `crashed` rows; the pool's `BM_PRECRASH` rows show `rc -6` on the same
  configs).
- The journals hold 6 further `crashed` rows outside that family. Each sits at the index where its job
  was relaunched or requeued: bs512 6503, bs1024 6196, bs2048 5299, and three in bs4096 during the
  compile-ahead restarts. A `crashed` row only means a config started and never finished. These 6 are
  interrupted configs, not compiler aborts. **Observed** (index against `queue/done.log`).

**The abort depends on M through the kernel's code path (M = 8 pair).** The three configs that abort
in the standalone repro were run at M = 8 and then at M = 16, back to back on one GPU, CLEAN.
- At M = 8 all three compile and run (2.5 to 3.7 ms per call). At M = 16 all three abort with the same
  `Bad machine code` error. **Observed** (`data/raw/fmoe-tune/llvm-abort-repro.jsonl`, session `m8-pair`).
- vLLM sets `naive_block_assignment` (skip `moe_align_block_size`, index tokens directly) when
  `M x top_k x 4 <= E`. That holds at M = 8 (256 <= 256) and not at M = 16. **Observed** (source).
- The two first-GEMM TTIRs differ in that region. At M = 8 there is one `tt.load` and four pointer
  operands fewer, and one `arith.select` more. **Observed** (IR dumps).
- That the abort needs the sorted-token variant together with the large `num_warps = 1` tile is
  **Inferred**. The flag was not toggled on its own at a fixed M, and the IR was not reduced further.
- The M = 8 result is consistent with batch 8 tuning through the family without an abort.

**The pruning rule.** The proposed rule drops `num_warps == 1` with `BLOCK_SIZE_M * BLOCK_SIZE_N >=
128 * 256` (`scripts/fmoe-tune/verify_prune.py`, which reads the rule from the PR's file).
- It removes all 11 distinct aborting configs at every batch size: the 10 from the journals plus one
  more from the standalone repro matrix (`BLOCK_SIZE_K 32, waves_per_eu 0, GROUP_SIZE_M 1`). The other
  two repro aborts are among the 10.
- It keeps all 16 tuned bests.
- It shrinks the space from 7,280 to 7,100 configs (-2.5%) at batch 1024 and up.
- **Derived**.

**The pruned family is slow.** Where the family compiled, its fastest member ranks:
- at the 96.7th percentile of the timed configs at batch 16, 96.6th at 128, 94.3rd at 1024 and 93.5th
  at 4096;
- 32.6×, 29.7×, 21.2× and 14.8× slower than that batch's best config, with its slowest member up to
  201× slower.

**Measured** (tuner timings; `scripts/fmoe-tune/family_rank.py`).

**Verification run.** Batch 16 with only the pruning lines added to the image's tuner (plus the FP8
and model-list patches, without the journal) ran all 2,332 configs in one process. It finished in
1,778 s with exit 0, using a fresh Triton cache and CLEAN isolation. The same tuner without the
pruning lines aborted at batch 16 (exit 134). **Observed**.

That run's best batch-16 config is `GROUP_SIZE_M 4, num_warps 2, waves_per_eu 0`. The journal run's
best is `GROUP_SIZE_M 8, num_warps 1, waves_per_eu 2`. Both share the tile 16×64×128. The two runs
were not matched in time, and the difference between them is **Not established** as more than tuning
noise.

### Results: the tuned TP1 config (draft vllm#72433, open at the time of writing)

**Serving, AITER off.** The tuned file lowers TPOT at c = 1, 32 and 128. At c = 8 the change is
within noise. Arms ran A B A B A B on one GPU, 08:45 to 09:29 UTC, all rounds CLEAN. Each cell is the
median of 3 rounds (`data/raw/fmoe-tune/serve-triton-e256n512.jsonl`).

| c | median TPOT, ms (default → tuned) | output tok/s | median TTFT, ms |
|---:|---:|---:|---:|
| 1 | 5.76 → 5.20 (−9.7%) | 165 → 181 (+10.1%) | 84 → 84 |
| 8 | 8.71 → 8.55 (−1.9%) | 816 → 824 (+1.0%) | 286 → 285 |
| 32 | 14.60 → 14.15 (−3.1%) | 1854 → 1893 (+2.1%) | 865 → 848 |
| 128 | 33.68 → 32.13 (−4.6%) | 3306 → 3450 (+4.4%) | 1325 → 1296 |

**Measured** (matched in time, 3 repeats). Notes on the table:
- At c = 1, 32 and 128, every round improves.
- At c = 8 the per-round TPOT changes are −2.3%, +0.1% and −1.9%, so that gain is **Not established**.
- The server logged 3 to 4 Triton JIT compiles during inference per server, in both arms. Some fell in
  measured windows: round 1 c128 in both arms, and round 3 c1/c8 in the tuned arm. That tuned c1 round
  is the 174 tok/s outlier. The medians are robust to one such round, but a cell is not clean of
  them. **Observed** (server log timestamps against result-file times).

**Port and container check.**
- The A/B served on port 8212 under the container name `fmoe-ab-triton-tp1`. Both are used by no
  other script in the experiment directories or in this repository.
- Every server log holds exactly its own requests, and no `address already in use`:
  - rounds 2 and 3: 1,368 completions = 8 warm-up + 1,360 bench;
  - round 1: 2,687 = 1,368 + 1,319 lm_eval, plus 50 chat requests for the 50-question GSM8K.
- No other job's traffic reached these servers. **Observed** (server logs).
- The task #36 runs started no server. Their container names (`fmoe-mb36`, `fmoe-mb36b`, `fmoe-rot-<bs>`,
  `fmoe-prof`) are likewise unique.

**Accuracy.** GSM8K results, round 1, one run per arm:
- `lm_eval` 5-shot (1,319, strict match): 0.8810 default, 0.8863 tuned.
- 50-question `evals.run`: 0.98 in both arms.

The lm_eval difference is within one stderr (about 0.009). **Measured**.

**Why c = 1 gains.** The in-model MoE kernel accounts for the TPOT drop. A `rocprofv3` trace of the
offline engine ran default, tuned, default, tuned on one GPU, 09:53 to 10:03 UTC, all CLEAN
(`data/raw/fmoe-tune/profile-moe-decode.csv`).
- At batch 1, `fused_moe_kernel` drops from 1,262 / 1,254 µs to 726 / 719 µs per decode step, over 80
  launches. That saves 0.53 ms per step against the 0.56 ms TPOT drop.
- At batch 8 it drops from 1,884 / 1,876 to 1,729 / 1,724 µs. That saves 0.15 ms against a 0.17 ms
  TPOT drop.
- **Measured**, with traced durations as upper bounds. The match between kernel saving and TPOT drop
  is **Derived**.
- At batch 1 the tuned config's first GEMM launches 8× the workgroups: 512 of 128 threads against 64
  of 256 (grid 65,536 against 16,384 threads), from smaller N tiles. That this extra parallelism is the reason it is faster is **Inferred**; no counter was
  collected.

**Kernel microbenchmark.** `benchmark_moe.py` timing the whole fused-MoE call was run with 3
interleaved reps, all CLEAN (`data/raw/fmoe-tune/micro-triton-e256n512.jsonl`). The tuned config is
faster or equal at every M from 1 to 4,096:
- 1.15× at M = 1;
- 1.24× at 2;
- 1.18× at 128 and 256;
- 1.09× at 4,096;
- 1.01 to 1.03× at 8, 32, 64, 1,024 and 2,048.

**Measured**. At M = 1 the microbenchmark gain (−13%) is well below the in-model kernel gain (−43%).
The microbenchmark runs synthetic routing outside the served cudagraph, and includes the full call
rather than the GEMM kernel alone. Which of these differences explains the gap is **Not
established**. The page's c = 1 claim rests on the serving and trace numbers, not on this table.

### Why the microbenchmark understates the gain (task #36)

At M = 1, `benchmark_moe.py` reports −13% for the tuned config, while in the model the MoE kernel drops
43%. The gap comes from how `benchmark_moe` builds its graph, and the tuner's choice does not depend
on it. Data: `data/raw/fmoe-tune/mb-methodology.jsonl`. Tool: `scripts/fmoe-tune/mb_moe.py`, a
standalone graph benchmark that runs the same `fused_topk` and `fused_experts` path and lets vLLM select
the config.

**Routing reuse is the cause.**
- `benchmark_config` captures 10 calls in one graph, and all 10 use the same gating tensor, so the
  same 8 experts are read 10 times in a row. In the model, every layer has its own weights and its own
  routing.
- Table: `fused_moe_kernel` per call at M = 1, first GEMM + second GEMM, default config → tuned. From
  the kernel trace, both arms on one GPU.

| setup | default (µs) | tuned (µs) | change |
|---|---:|---:|---:|
| in the model (`profile-moe-decode.csv`, raw trace split by GEMM) | 23.43 + 8.13 | 12.36 + 5.78 | −42.5% |
| `cold`: 40 weight sets, independent routing per call | 23.95 + 8.22 | 12.80 + 5.89 | −41.9% |
| `rot1`: 1 weight set, independent routing per call | 23.40 + 7.85 | 12.29 + 5.47 | −43.2% |
| `bm`: 1 weight set, shared routing (the `benchmark_moe` method) | 15.49 + 6.25 | 10.22 + 4.57 | −32.0% |
| `bmdyn`: as `bm`, dynamic activation quant | 15.33 + 6.16 | 10.27 + 4.68 | −30.4% |

- `cold` and `rot1` reproduce the in-model kernel times within 4%. **Measured**.
- `rot1` matches `cold`, so what matters is reading the same experts again, not the number of weight
  sets. **Measured**.
- The static random activation scales that `benchmark_moe` passes change nothing (`bm` against
  `bmdyn`). **Measured**.
- With shared routing, the default config's first GEMM runs 34% faster (23.4 → 15.5 µs) and the tuned
  one's only 17% faster (12.3 → 10.2). That gap is what shrinks the reported gain.
- That the repeated experts' weights (about 24 MB of FP8 at M = 1) are served from L2 and MALL
  instead of HBM, and that the default config's 64 workgroups of 256 threads (against the tuned 512 of 128) suffer more from
  HBM latency, is **Inferred**. No cache counters were collected.

**Whole-call timing dilutes the percentage further.**
- `benchmark_moe` times the whole call. Besides the two GEMMs, that includes `fused_topk`, the
  activation quant, `silu_and_mul` and the sum, about 20 µs at M = 1.
- In event time per call, `bm` gives 44.0 → 37.0 µs (−15.8%), which reproduces the −13% of the
  `benchmark_moe` run. `cold` gives 54.7 → 41.1 µs (−24.7%).
- The absolute saving under `cold` is 13.5 µs per call, against 13.4 µs per layer in the model. The
  `bm` saving is 7.0 µs. **Measured**.

**Other batch sizes.**
- At M = 128 every method agrees on −16%, since all experts are touched anyway.
- At M = 8 and 16 the differences are small: `bm` gives 0.0% and −5.0%, `cold` gives −1.8% and −3.3%.
- **Measured**.

**The tuner's choice does not depend on it.** A tuner variant gives each of the 10 captured calls its
own routing (`scripts/fmoe-tune/benchmark_moe-per-call-routing.diff`, 5 lines).
- At batch 1, 4 and 8 it picks a different config than the shared-routing tuner. For example, at
  batch 1 it picks `num_warps 4, waves_per_eu 4` instead of `2, 2`, with the same tile.
- Swapping those three entries into the file changes nothing outside noise under either method:
  `cold` −0.7% to +0.2%, `bm` −0.3% to +1.1%, 3 interleaved reps. The kernel traces agree: 18.72 against
  18.79 µs at M = 1. **Measured**.
- So the configs near the top are tied, and the shared-routing method only misreports the size of the
  gain over the default. That holds for this shape at these batch sizes. Whether it holds for other
  shapes, or at the batch sizes not re-tuned here, is **Not established**.
- A vLLM change to `benchmark_moe` (per-call routing in the captured graph) would make its reported
  speedups match the model, but no tuned config in this study would change. It is a reporting fix, not
  a tuning fix.

**Not established.** This does not show that the tuned file helps TP2, which resolves to the
DeepSeek-V3 `N=256` file. Nor does it show anything with AITER on, which reads AITER's tables, not
this file.

## AITER arm (AITER on)

The E256/top-8 decode tuner (tokens 1 to 512) finished with isolation CLEAN (65 samples).
**Observed** (tuner output; `configs/tuned_qwen4_fp8blk_e256k8_decode_gfx942.csv`):
- Every one of the 10 tiers chose a 1-stage ASM kernel:

  | tokens | kernel |
  |---|---|
  | 1 to 4 | `fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_32x128` |
  | 8 to 32 | `..._32x256` |
  | 64 to 512 | `..._ps_32x256` |

- Batch-1 time is 27.7 us.
- The tuner selected no emsort kernel, so nothing had to be excluded from the tuned table.
- The faulting candidates left no row in the tuner's profile output.

The tuned rows are appended to the image's default merged table to form the "tuned" arm (3,608 base
rows + 10, no key overlap). AITER falls back to a smaller tier only above 32,768 tokens. So tiers
above 512 still take AITER's default heuristic in both arms; they do not reuse the decode rows.
**Observed** (source read, `aiter/fused_moe.py` `_PADDED_M_TIERS`).

Lead, not a finding: the image ships two gfx942 manifests that list
`fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3`:
- `aiter_meta/hsa/gfx942/fmoe/silu/fmoe_bf16_blockscaleBf16_g1u1_silu.csv` gives `tg_num_perCU` 1;
- `fmoe_bf16_blockscaleFp8_g1u1_silu.csv` gives 2.

Whether this mismatch has anything to do with the GPU fault is **Not established**. The standalone
repro is meant to test it.

### Serving A/B: the tuned rows are slower

**The tuned table loses to AITER's default heuristic at concurrency 1 and 32, gains about 1% at 8,
and ties at 128.** **Measured**.
- Both arms ran with `VLLM_ROCM_USE_AITER=1`. They differ only in `AITER_CONFIG_FMOE`: the image's
  merged default table, or the same table plus the 10 tuned rows.
- One GPU, arms interleaved A B A B A B (3 rounds) between 02:35 and 03:17 UTC.
- Every round was isolation CLEAN, and no request failed.
- Workload: `vllm bench serve`, random dataset, 1,024 input and 256 output tokens, `--ignore-eos`,
  seed 0. `--num-prompts` is 16 at concurrency 1 and 8 x concurrency otherwise.
- Data: [`data/raw/fmoe-tune/serve-aiter-e256k8.jsonl`](data/raw/fmoe-tune/serve-aiter-e256k8.jsonl).

| concurrency | output tok/s, default (3 rounds) | output tok/s, tuned (3 rounds) | tuned / default |
|---:|---|---|---:|
| 1 | 201.66, 200.92, 201.41 | 195.05, 194.73, 194.34 | 0.967 |
| 8 | 861.52, 856.43, 858.26 | 868.16, 872.57, 866.10 | 1.012 |
| 32 | 2097.65, 2094.39, 2087.37 | 2024.33, 2025.62, 2023.62 | 0.967 |
| 128 | 3609.05, 3646.98, 3611.80 | 3625.72, 3572.40, 3645.39 | 0.998 |

The ratio is of the three-round means (**Derived**). Median TPOT at concurrency 1 is 4.62 to 4.65 ms
for default and 4.81 to 4.82 ms for tuned.

Quality is unchanged within what these samples can show. **Measured**, round 1 of each arm:
- the repository's 50-question GSM8K (`evals.run`, thinking off, max 4,096 tokens): 0.98 and 0.98;
- `lm_eval` 0.4.13 `gsm8k`, 5-shot, all 1,319 questions (`local-completions`, no chat template):
  - strict match: 0.8757 (default) and 0.8795 (tuned);
  - flexible extract: 0.8567 and 0.8582.

Which kernels ran. **Observed** (server logs):
- Tuned arm: the tuned 1-stage ASM rows at tiers 1 to 512.
- Default arm: AITER's 2-stage default at tiers 1 to 32, and its 1-stage default from 64 up.

Why the tuner never offered the 2-stage path:
- For every one of the 10 tiers, the tuner logged
  `please check errRatio, stage1 and stage2 should be valid together!`. Its profile output holds only
  1-stage rows. So every 2-stage candidate failed the tuner's own accuracy check, and the tuner could
  only choose among 1-stage kernels. **Observed** (tuner log and profile).
- That this is why the tuned rows lose is **Inferred**. It is consistent with two facts: the default
  arm runs a 2-stage path at decode, and it scores normally on GSM8K. No control here times the
  2-stage candidates in isolation.
- Whether the 2-stage check fails because of the tuner's harness or because of the kernels is
  **Not established**.

Consequence: these rows do not go upstream. With AITER on, the default heuristic is the better decode
configuration on gfx942 for this shape, of the two measured here.

### Emsort kernel: wrong output, no fault, when called through `fused_moe`

Three kernels were called directly through `aiter.fused_moe` on Qwen4's MoE shape, outside the tuner
([`data/raw/fmoe-tune/emsort-repro.jsonl`](data/raw/fmoe-tune/emsort-repro.jsonl), M = 1 to 64, one
process per case). The emsort kernel does not fault, but its output is wrong at every M.
**Observed**, synthetic inputs, AITER `0.1.29.post1`.

| kernel | relative L2 error vs fp32 reference, M = 1 to 64 |
|---|---|
| `fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_32x128` (control, the tuned decode kernel) | 0.043 to 0.045 |
| `fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_flat_pf3` | 0.043 to 0.045 |
| `fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3` | 7.7 to 22.4 |

- The control's error is the FP8 quantization floor of this reference.
- No output contained a NaN.
- The log of each emsort case names the emsort kernel as the one launched, so the wrong output comes
  from that kernel, not from a fallback.

Relation to upstream issues:
- This matches aiter#8779, which reports wrong emsort output on gfx942.
- The tuner faults (`HSA_STATUS_ERROR_MEMORY_FAULT`) did not reproduce on these inputs. That fits
  aiter#8408: the tuner gives FLAT and emsort candidates inputs they do not expect.
- Which of the two kernels the tuner loaded just before each fault actually faulted is **Not
  established**. The repro shows only that neither faults on `fused_moe`'s own inputs.
- The manifest `tg_num_perCU` mismatch (1 vs 2, above) is still only a lead. Nothing here connects
  it to the wrong output.
