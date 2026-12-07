# MTP on MI300X: acceptance variance and the lower TTFT under MTP

Two open questions from [`baseline.md`](baseline.md) and F35: why MTP k=3 acceptance at c=1 differs between servers of the same
arm, and why median TTFT at c=8/c=32 is 3 to 4 times lower with MTP on. Image `qwen4-gfx942` (see [`runtime/BUILD.md`](runtime/BUILD.md)),
official FP8 checkpoint, TP1, one server per GPU. Data: [`data/raw/mtp/`](data/README.md); scripts: [`scripts/mtp/`](scripts/mtp/).

## 1. Acceptance variance comes from the AITER MoE kernel

Method. 12 fixed chat prompts (4 code, 4 explanation, 4 C), temperature 0, thinking off, 256 output tokens, one request at a time.
Per-request acceptance is the delta of the runtime's `spec_decode` counters around each request. Every server answers the prompt set
3 times (passes). Records hold an output hash, never text.

| arm | servers x passes | aggregate acceptance, min to max over runs | prompts with one output hash across all passes |
|---|---|---|---|
| AITER off, MTP3 | 3 x 3 | 0.5088 to 0.5088 | 12/12 (and the same hash on all 3 servers) |
| AITER on, MTP3 | 3 x 3 | 0.5004 to 0.5231 | 0/12 (3 distinct outputs per prompt in every server) |
| AITER on, MTP off | 1 x 3 | n/a | 0/12 |
| AITER on, `VLLM_ROCM_USE_AITER_MOE=0`, MTP3 | 2 x 3 | 0.5237 to 0.5237 | 12/12 (same hash on both servers) |
| AITER on, `AITER_KSPLIT=1`, MTP3 | 1 x 3 | 0.5024 to 0.5214 | 0/12 |

Isolation runs, MTP off, AITER on, 12 prompts x 2 passes each: switching off only the AITER MoE path gives 12/12 identical outputs;
switching off only the AITER linear and Triton GEMM path, only the RMSNorm path, or only the MHA path leaves 0/12 identical.

- **Measured.** With AITER off, the same fixed prompts give bit-identical outputs and identical acceptance (to four decimals) across
  3 fresh servers and 3 passes. With AITER on, the same prompts on the same server give a different 256-token output on every pass,
  with or without MTP, and per-request acceptance for one prompt moves by up to 0.12 (median 0.09) across the 9 runs; single requests
  range 0.36 to 0.67 (AITER off: 0.40 to 0.62, across prompts only).
- **Measured.** The nondeterminism sits in the AITER MoE path: disabling only it restores identical outputs, and disabling the
  other AITER paths one at a time does not. The split-K heuristic is not the cause: `AITER_KSPLIT=1` (no split, no memset) is still
  nondeterministic ([`moe-memset.md`](moe-memset.md)).
- **Derived.** The aggregate acceptance over 12 prompts x 256 tokens moves by 0.023 between runs with AITER on, so a benchmark
  that reports acceptance from one short run on an AITER-on server carries about that much noise, and a per-request or small-sample
  figure carries more. This is consistent with F22 (AITER MoE not repeatable); here it is tied to the output and to acceptance.
- **Inferred.** Because MTP verification replays the target model, an output that changes between runs changes which draft tokens
  are accepted. We did not locate the kernel-level cause inside the AITER MoE path (sort order, accumulation order, or an
  uninitialized buffer would all fit); that needs a dump of the MoE inputs and outputs across two runs.
- **Not established.** The size of the effect at higher concurrency (this run is c=1 only); whether the quality (KL) instrument sees
  the AITER-on drift; whether the drift is a correctness problem or only an ordering problem. The AITER-off and MoE-off arms are
  deterministic, but a deterministic server is not the same as a batch-invariant one: we did not test the batch-invariant mode
  (`VLLM_BATCH_INVARIANT`: see section 4, it does not start with this model) and did not compare outputs across batch compositions.
- The AITER-MoE-off arm accepts slightly more (0.5237) than AITER off (0.5088) with both deterministic, so the AITER linear,
  RMSNorm and attention paths also shift the numerics. One prompt set, 3072 tokens per arm: treat the 0.015 gap as indicative.

Consequence for the c=1 gains. F35 and the baseline compare AITER-on and AITER-off arms and MTP arms at about 1% resolution; the
AITER-on acceptance is not repeatable at that resolution, so an acceptance difference below roughly 0.03 between two AITER-on servers is noise.

## 2. The lower TTFT under MTP is a benchmark synchronization effect

Observation (reproduced). Same GPU type, AITER off, one server per arm, run side by side in time, random 1,024 in / 256 out,
`--ignore-eos`, c=8, 48 prompts: median TTFT 287 to 291 ms with MTP off, 99 to 113 ms with MTP3 (three seeds, plus a repeat).

- **Measured.** Prefix cache is not involved: hits were 0 for every cell in both arms.
- **Measured.** Per-request TTFT shows two clusters. With MTP off, 42 of 48 requests (c=8, seed 1) wait 286 to 297 ms and 6 wait about
  153 ms; with MTP3, 30 of 48 are at 94 to 116 ms, 11 at 166 to 195 ms and 7 at 303 to 305 ms. 290 ms is the time to prefill 8
  prompts (8,192 tokens) in one batch; 100 ms is one prompt prefilled alone.
- **Inferred, then tested.** With every request generating exactly 256 tokens at the same per-step rate, the 8 concurrent
  requests finish together and the 8 replacements arrive together, so each replacement waits for a full 8-prompt prefill. MTP
  makes the per-request step count vary (acceptance differs per request), so completions spread out and each replacement is
  prefilled almost alone. Control: with output lengths varied (`--random-range-ratio 0.5`, 131 to 384 tokens), MTP off drops to
  88 ms median TTFT at c=8 (two seeds), against 98 to 103 ms with MTP3. The gap disappears when the lockstep is broken without
  changing anything on the server.
- **Measured.** At c=32 the same shape: 889 ms (MTP off) vs 174 ms (MTP3) with fixed lengths; 105 vs 152 ms with varied lengths
  (MTP off is now lower).
- **Not established.** Server-side per-step scheduling traces were not collected, so the lockstep is read from the client
  side TTFT clusters only. The preemption counter was not exported by this build.

So the MTP-on TTFT is not faster prefill. Fixed-length benchmarks (`--ignore-eos` with the default zero range ratio) synchronize a
deterministic server's requests into waves, which inflates TTFT and deflates output throughput at c>1 for any arm whose per-request speed is
identical. Any TTFT or throughput comparison between spec-decode and plain decode on such a workload carries this hazard; use
a length range, or open-loop arrivals, for TTFT.

## 3. F38 (server unreachable with MTP k=1, AITER on): a harness collision, not a runtime fault

- **Not reproduced.** Official FP8, AITER on, MTP k=1, `max-model-len 16384`, 6 attempts of `vllm bench serve` at c=4 (16 requests,
  random 1,024 in / 256 out) against one server each: 6/6 attempts completed 16/16 requests on `qwen4-gfx942` and 6/6 on the
  upstream nightly image `nightly-899943466f2d`; the server answered `/health` after every attempt and its log has no error lines.
  **Measured** (`data/raw/mtp/f38-repro.jsonl`; each server log was checked to contain all 108 completion requests, 6 x (16 + 2 warm-up)).
  A first nightly attempt of mine was discarded: my server shared the harness's fixed port, its log held 0 requests, and the bench had
  talked to someone else's server.
- **Measured.** The failing runs are explained by that same collision. `fusion/ab_seq.sh` hard-codes port 8311 and the container name
  `ab-S`, and removes that container at the end of every round. The F37 MTP k=1 run (`ksmtp`, 7 of its 18 cells returned 0 of 32
  requests) ran from 09:55 to 10:28 UTC; the router sort A/B (`sort`, same script) ran from 10:04, and the two jobs' rounds finish
  finish within seconds of each other, repeatedly (`ksmtp-A-c1-r2` 10:09:27.97 and `sort-A-c1-r0` 10:09:28.56; `ksmtp-A-c1-r4` 10:21:19 and `sort-A-c1-r2` 10:21:24). Four of the six `ksmtp` server logs from that window are empty (`docker logs` of a
  container that another job had already replaced or removed); the earlier `ksmtp` run, with no second job, completed 18/18
  (`e2e-mtp1-partial`). Timeline: `data/raw/mtp/f38-collision-timeline.jsonl` (30 cells: finish time, completed, failed).
- **Inferred.** The 7 empty cells are rounds where the other job's server, or its `docker rm -f ab-S`, occupied the port or removed the
  server mid-run. We did not capture the moment of the collision.
- **Not established.** Whether any cell of the `sort` run (12 cells, none reported failures) benchmarked the other job's server
  instead of its own: a completed run on a shared port does not tell which server answered. Those numbers need a check that the
  server log of the intended arm contains the requests.
- Error class for the upstream question: none observed (no OOM, hang or HIP fault). Not an upstream issue. Fix on our side: give each
  `ab_seq.sh` job its own port and container name (derive from `$NAME`), and assert after each cell that the intended server's log
  saw the requests.

## 4. Where the AITER MoE nondeterminism sits, and what a deterministic option costs (F39 follow-up)

- **Observed.** The profiled AITER MoE path is two CK `kernel_moe_gemm` block-scale launches (FP8 fnuz weights, BF16 output) plus a
  buffer-zero fill. In the kernel template of the second launch (stage 2, down projection) the output data operation is `AtomicAdd`
  (`InMemoryDataOperationEnum` 1); stage 1 writes with `Set` (0). Kernel names from the rocprofv3 trace of the AITER-on MTP-off run.
- **Inferred.** Stage 2 accumulates the 8 routed experts' contributions into the zeroed BF16 output with atomics, so the add order, and with
  it the BF16 rounding, can change between runs. That fits the isolation result of section 1 (only the AITER MoE path matters) and the
  zeroing fill kernel; it is not isolated by a control here. `AITER_KSPLIT=1` removes the split-K path and the nondeterminism stays, so
  the stage-1/stage-2 split heuristic is not the source.
- **Measured.** Two switches that look like determinism options do not help: `AITER_FLYDSL_FORCE_REDUCE=1` (route-reduce mode of the
  FlyDSL stage 2, not the CK kernel used here) still gives 0/12 identical outputs across passes; `VLLM_BATCH_INVARIANT=1` does not
  start at all with this model: the engine stops during initialization with a `RuntimeError` "batch_invariant mode is not supported for
  GDN_ATTN" (error class: unsupported-backend refusal; 30 of the 40 layers are GDN). So batch-invariant mode does not route around the
  AITER MoE path on ROCm for this model; it is unavailable.
- **Measured.** The one deterministic switch found is `VLLM_ROCM_USE_AITER_MOE=0`, which moves the routed experts to vLLM's own MoE
  path and leaves the other AITER paths on (section 1: identical outputs and acceptance across passes and servers). No switch for a
  non-atomic CK stage 2 was found in the AITER Python layer.
- **Measured, cost at c=1.** Official FP8, AITER on, random 1,024 in / 256 out, 32 prompts, seeds 0 to 2, two fresh servers per arm on two GPUs run at the same time
  with the order mirrored between GPUs (`data/raw/mtp/moe-off-tpot.jsonl`, 24 rows):

| arm | median TPOT ms (6 runs) | median output tok/s | TPOT range |
|---|---|---|---|
| AITER on, MTP off | 4.62 | 201.8 | 4.62 to 4.63 |
| AITER on, `AITER_MOE=0`, MTP off | 5.39 | 175.2 | 5.38 to 5.40 |
| AITER on, MTP3 | 3.52 | 262.1 | 2.97 to 3.76 |
| AITER on, `AITER_MOE=0`, MTP3 | 3.85 | 246.3 | 3.76 to 3.93 |

  The deterministic option costs +16.7% TPOT with MTP off and +9.4% with MTP3 (median of 6 against median of 6). The MTP3 AITER-on arm
  differs between the two servers for the same seed by 3 to 5% (for example 3.44 and 3.62 ms at seed 0) and the MoE-off arm does not
  (3.84 and 3.86), which is the same nondeterminism seen through speed instead of through output.
- **Not established.** Whether a CK stage 2 with a reduce epilogue would be deterministic and as fast (needs a kernel change, outside
  this thread); the cost at c>1 (this is c=1 only); whether the MoE-off path would be competitive after tuning (F11 and
  `fmoe-tune.md` cover the Triton MoE configs).

## What this changes in earlier records
- `baseline.md`, "Observed, unexplained" on TTFT: explained here; the c=8/c=32 TTFT gap should be cited with the varied-length control.
- Throughput comparisons at c=8 (MTP off 815, MTP3 815 to 1008 tok/s with fixed lengths; 696 to 715 vs 864 to 930 with varied lengths)
  keep the MTP-on advantage but its size changes with the workload shape.
- F35 acceptance spread is reproduced and located (AITER MoE); AITER-off acceptance is exactly repeatable.
- F38 should be marked a harness collision (section 3); the F37 MTP k=1 cells that failed are invalid rows, and the `moe-router/e2e` sort run needs the server-log check above before its numbers are quoted.

## Upstream angle
An AITER-on server is not repeatable at temperature 0 on gfx942 (any model with the AITER fused-MoE path); worth an AITER or vLLM issue
once the kernel-level cause is located. Not filed.
