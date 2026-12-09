# vllm#43190 (fused shared-expert sigmoid gate) end to end on MI300X, recipe config (F58)

**Result: the gate is not met.** On the recipe's default path, c=1 without MTP, the patch changes median TPOT by **+0.5%**
(4.642 ms stock, 4.663 ms patched); the declared gate was an improvement of at least 3%. **Measured** (matched in time).
The kernel does what it claims. With the shared-expert stream turned off it removes 5.2% at c=1, close to F57's
4.2% kernel-time bound. On the default path, though, vLLM already runs the shared expert on a second stream at decode,
so the glue it removes is hidden behind the routed experts (Inferred; no trace of the overlapped step was taken). Correctness is fine:
- GSM8K: within run-to-run noise.
- Real-weight error: slightly lower than stock.

Outcome per the gate: no review comment on [vllm#43190](https://github.com/vllm-project/vllm/pull/43190) and no pull
request.

Data: [`data/raw/shared-gate-e2e/`](data/raw/shared-gate-e2e/). Scripts: [`scripts/shared-gate-e2e/`](scripts/shared-gate-e2e/).
Context: [`moe-glue.md`](moe-glue.md), "Official checkpoint, default path" (F57).

## Setup

- **Image and command.** `vllm/vllm-openai-rocm:nightly-899943466f2d…` (digest `sha256:ae33d5e7…`, vLLM 0.35.0rc1.dev376),
  the one vllm#72457 tested. The recipe's MI300X command is used: official `Qwen/Qwen4-35B-A3B-FP8`, TP1,
  `VLLM_ROCM_USE_AITER=1`, `VLLM_USE_RUST_FRONTEND=1`, `--enable-prefix-caching --max-model-len auto`, tool and
  reasoning parsers. `mtp3` adds the recipe's MTP3 config; `mtp0` has no speculation.
- **The patch.** #43190 at `67de33772e` is open and was last updated 2026-10-02; GitHub marks it conflicting with `main`.
  - Against the nightly image's `qwen3_moe.py`, which is identical to vLLM `main` at `cc5391ef58`, two of its three
    `qwen3_moe.py` hunks apply. The import hunk is rejected because the import block has changed.
  - The import is re-added by hand next to `maybe_fused_act_quant`. The new `shared_expert_gate.py` applies unchanged.
  - `qwen2_moe.py` is not needed for this model.
  - The result is [`vllm43190-on-nightly-899943466.diff`](scripts/shared-gate-e2e/vllm43190-on-nightly-899943466.diff).
  - The `patched` arm mounts the two resulting files over the image's.
- **The path is the patched one (Observed, probe).**
  - Source read: Qwen4's MoE block builds its shared expert as `Qwen3NextMLP`, which is `Qwen3MoeMLP`, with
    `expert_gate = shared_expert_gate`. That gate is `ReplicatedLinear(2048, 1, quant_config=None)`, so BF16.
  - A `sitecustomize` probe ([`sgprobe_sitecustomize.py`](scripts/shared-gate-e2e/sgprobe_sitecustomize.py)) counts
    calls in both arms. In every server start, `Qwen3MoeMLP.forward` applies the gate at least 10,000 times on the Python
    side (warmup, capture and eager steps; graph replays are not visible).
  - In every patched start, `fused_shared_expert_gate` took its Triton kernel at least 10,000 times and its fallback 0
    times. First input: x `[16384, 2048]` BF16, weight `[1, 2048]` BF16.
- **Timing.** [`ab_gate.sh`](scripts/shared-gate-e2e/ab_gate.sh), the `ab_seq.sh` conventions:
  - one GPU, one server at a time, rounds stock/patched ABAB x3 per setting;
  - per round a 16-request warmup, then random 1,024-in/256-out with `--ignore-eos`: c=1 with 32 prompts, c=8 with 64;
  - median TPOT per cell, quoted as the median of the three rounds per arm.
  - Every cell's server saw exactly its requests: 136 completion requests per start, 52 in the control.
  - Port 18975, container `sg55-<setting>`, unique to this job.

## Speed

| setting | c | stock TPOT ms (3 rounds) | patched TPOT ms (3 rounds) | median change |
|---|---|---|---|---|
| MTP off | 1 | 4.635, 4.642, 4.645 | 4.663, 4.695, 4.653 | **+0.46%** |
| MTP off | 8 | 8.308, 8.237, 8.266 | 8.204, 8.341, 8.312 | +0.56% |
| MTP3 | 1 | 3.280, 3.609, 3.748 | 3.480, 3.272, 3.493 | -3.6% |
| MTP3 | 8 | 7.276, 6.977, 6.806 | 7.012, 6.477, 6.436 | -7.2% |
| MTP off, shared-expert stream off (control) | 1 | 5.072, 5.112, 5.110 | 4.820, 4.857, 4.842 | **-5.2%** |

**Measured** (matched in time).
- **MTP off.** The two arms are within 0.5%, and patched is the slower one in two of three c=1 pairs.
- **MTP3.** The rows are not readable as a result. Stock alone spans 3.28-3.75 ms at c=1 (14%), and the patched rounds
  sit inside that range.
  - Mean acceptance length per server start ranges 2.13-2.22 (stock) and 2.11-2.17 (patched). It is summed over the
    whole start, so it cannot be matched to the c=1 cell.
  - This is the AITER acceptance variance of F39. **Not established**: any MTP3 effect of the patch.

**Why the default path shows nothing.** At decode, vLLM runs the shared expert on an auxiliary stream:
`SharedExpertsOrder.MULTI_STREAM_OVERLAPPED` when the step has at most `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` (256)
tokens and the platform is CUDA-like, which includes ROCm (source read, **Observed**). The gate GEMV, sigmoid and multiply
therefore overlap the routed experts on the main stream.

The control sets `VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` in both arms, so the shared expert runs serially. Then the patch
gains 5.2% at c=1, against F57's graph-replay bound of 4.2% (191 µs of 4.58 ms). **Measured**. The same control also shows
what the stream is worth on stock: 5.11 ms serial against 4.64 ms overlapped (-9%). The overlap is the reason the
microbenchmark bound did not carry over. That reading is **Inferred** from the two pairs; no trace of the overlapped step
was taken.

## Correctness

**GSM8K** ([`gsm8k_gate_ab.sh`](scripts/shared-gate-e2e/gsm8k_gate_ab.sh); `gsm8k.jsonl`). Setup:
- Harness: lm_eval 0.4.13, 5-shot, all 1,319 items, greedy, 16 concurrent requests, `/v1/completions`. There is no chat
  template, so thinking is off.
- Serving: the recipe command with MTP3, order stock, patched, patched, stock.
- Checks: each server log has 1,319 requests. Port 18976, containers `sg55-gsm-<arm>-<i>`.

| run | arm | strict | flexible |
|---|---|---|---|
| 0 | stock | 0.8787 | 0.8560 |
| 1 | patched | 0.8666 | 0.8484 |
| 2 | patched | 0.8817 | 0.8567 |
| 3 | stock | 0.8757 | 0.8552 |

**Measured** (matched in time).
- Pooled strict: 0.8772 (stock) against 0.8741 (patched). Pooled flexible: 0.8556 against 0.8525.
- The two patched runs alone differ by 0.015.
- Every pair has McNemar exact p ≥ 0.11, within and across arms.
- About 10% of responses are byte-identical between any two runs, so serving is nondeterministic in both arms (F39).
- These strict scores are lower than the recipe's 0.954. That number came from chat completions with thinking off and a
  different harness, so the two are not comparable.

**Real weights, real inputs** ([`l2_realw.py`](scripts/shared-gate-e2e/l2_realw.py); `l2-realw.jsonl`). Setup:
- Weights: the BF16 shared expert and gate of layers 0, 20 and 39.
- Inputs: the MoE-input rows captured in task #46, 512 decode and 512 prefill rows per layer.
- What is compared: the shared expert runs in BF16 as the model runs it. Then the stock tail
  (`sigmoid(rocm_unquantized_gemm(x, wg)) * out`) and #43190's kernel are each compared with an fp32 reference of the
  whole shared expert.

| layer, rows | stock rel L2 | fused rel L2 | fused vs stock |
|---|---|---|---|
| 0, decode | 0.00305 | 0.00269 | 0.00272 |
| 0, prefill | 0.00382 | 0.00349 | 0.00278 |
| 20, decode | 0.00423 | 0.00370 | 0.00306 |
| 20, prefill | 0.00410 | 0.00364 | 0.00297 |
| 39, decode | 0.00477 | 0.00407 | 0.00344 |
| 39, prefill | 0.00412 | 0.00384 | 0.00263 |

The fused kernel is closer to the reference in all six cells. It accumulates the gate dot in fp32 and multiplies in fp32
before one rounding. The outputs are not bitwise equal to stock. The largest element difference is 0.0039-0.0078 in
layers 0 and 20, 0.0156-0.0625 in layer 39, whose output RMS is 0.11-0.39. **Measured**.

## Reading

- The 4.2% bound in F57 is real kernel time, but on the recipe path it is off the critical path. A gain from removing
  shared-expert glue at decode needs the main stream to wait on the auxiliary stream. Nothing here shows that it does at
  c=1 or c=8. **Not established**: whether larger batches above the 256-token stream threshold, i.e. prefill-heavy steps,
  gain. Those steps run serially, and the control suggests about the bound's size per step there. They were not timed.
- The same applies to F57's own row-fused kernel and fold variant: both remove glue that is hidden on this path. Before
  any of them is worth a pull request on ROCm, it needs an end-to-end run of the default path.
- The patch does no harm on correctness. #43190 stays a reasonable change on its own terms, for the serial case and for
  any platform without the overlap. The gfx942 data here does not argue for or against it strongly enough to comment.
