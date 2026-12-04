# Research thread — Qwen4 inference optimization

**Status: proposed; no local measurements, runtime changes or GPU reservation.**
This is the first intake under the
[new-model playbook](../docs/new-model-optimization-playbook.md).
It is a vehicle for extending existing research, not a claim of acceleration.

## Sources and architecture

Primary sources checked 2026-12-04:
- [Official Qwen4-35B-A3B card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Official FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
- [vLLM deployment recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)
- [Hugging Face release overview](https://huggingface.co/blog/qwen4)
- [MLX oQ4e MTP checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)
- [MLX oQ6e MTP checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp)

The card describes a multimodal MoE with a 35B backbone (3B active),
additional 20B n-gram embeddings and 2B MTP parameters, 40 layers with
Gated DeltaNet and Qwen Sparse Attention in a 3:1 pattern, and a native
1,048,576-token context. These are publisher specifications, not local
measurements. The vLLM recipe describes native NVFP4 KV cache and FP8
indexer state, with different hardware-specific paths. Record immutable
checkpoint and runtime revisions before executing; no revision is pinned yet.

The release overview explicitly documents oMLX Metal kernels for QSA and
gated residual, image input, MTP and PLE SSD offloading. It also describes
mlx-lm support as being integrated into the official repository. Verify the
installed versions and checkpoint compatibility; published support is not a
local smoke test.

The vLLM AMD recipe names MI350X/MI355X, not gfx942; this is a documentation
gap, not proof of incompatibility. Its documented gfx950 path uses MXFP4
routed experts for both BF16 and FP8 checkpoints, with different precision
for the remaining layers, AITER and a persistent decode path. Do not assume
that this path, NVFP4 KV cache or the same flags work on gfx942. Inspect
actual dispatch and effective precision before choosing a reference.
The AMD recipe and MLX conversions are different artifacts, not precision-
matched controls.

## Questions and priorities

| Priority | Question | Evidence needed |
| --- | --- | --- |
| P0 | Can an available runtime serve the checkpoint correctly and fit the intended context? | Pinned smoke test, launch settings, memory and fallback inventory |
| P0 | Which phases dominate latency at different context lengths and concurrency? | Paired baseline and profiles including embeddings, QSA, GDN, MoE and residual operations |
| P1 | Does recurrent/sparse state reuse advance across growing sessions? | Cold/warm and continuation trace, checkpoint and uncached suffix; extend EXP-001/003 |
| P1 | When does MTP pay for verification? | MTP off, supported fixed depths 1/2/3 and adaptive where available; extend EXP-002 |
| P1 | Which precision choices reduce memory or latency within a predeclared quality budget? | Reference vs FP8/available INT4, component-sensitive ablations and held-out evaluations |
| P1 | Does n-gram residency or lookup dominate any workload? | Host/device footprint, transfer/lookup profiles and controlled residency variants if supported |
| P2 | Do operator, scheduling or parallelism changes improve end-to-end serving? | Isolated profile and matched workload regression |
| P2 | Can weight-changing compression offer a better quality/cost tradeoff? | Separate experiment and budget; structured pruning, low-rank, distillation only if justified |

Start with the playbook's small matrix and text-only workloads. Pin sampling,
tool parsing and cache settings. Expand to 64K/128K/256K/512K/1M only after
the preceding context fits and passes correctness checks. Validate multimodal
and tool workloads separately. Compare native sparse architecture only with
controls that preserve its semantics; it is not the optional SpecPrefill
mechanism used in EXP-001.

## Parallel platform execution

Both tracks can start independently using the shared playbook. These are
proposed work assignments, not claims that hardware has been allocated.

| Track | Initial baseline and work | Upstream targets |
| --- | --- | --- |
| Apple Silicon / Mac | Use existing oMLX harness and supported oQ checkpoint; test fit, MTP off/on, PLE RAM vs SSD, QSA/GDN/gated residual Metal paths, memory pressure and cache reuse. Compare oQ4e/oQ6e only after separate fit and quality checks. | oMLX, MLX/MLX-LM or MLX-VLM as applicable |
| AMD / ROCm | Verify gfx942 build and operator coverage, establish BF16/FP8 or feasible reference with effective precision recorded; profile QSA, GDN, fused MoE, AITER, MTP, PLE host transfers, KV/state cache and TP/EP where applicable. | vLLM, AITER or relevant ROCm component |

Suggested research branches: `research/qwen4-mac` and
`research/qwen4-amd`. Each agent keeps a separate worktree and experiment
output namespace; common changes to the harness or schema are coordinated
through their own reviewed PR. Use the same workload seeds, metrics and
quality gates but platform-local controls. The Mac track can reuse the
current harness without waiting for the AMD adapter. The AMD track can use
native vLLM benchmarks first and map their metrics only where semantics
agree. A common backend abstraction is not a prerequisite for either track.

Public results require separate authorization and reproducible runs. If AMD
publication is not authorized, keep that work in an approved private location
and report no private observations in this public project. The public Mac
track can continue regardless. Do not compare throughput across platforms as
a controlled hardware result when weights, precision or runtime differ.

## Execution order and promotion

1. Source/config inspection and runtime capability inventory; identify a
   publication-authorized test environment.
2. Reuse workload generator, schema and client where applicable. Add a
   backend adapter only for a runtime that can actually be exercised.
3. Smoke test, baseline, profile; record unsupported cells and failures.
4. Select independent hypotheses using the profiles; run cache, MTP and
   precision studies in parallel only with isolated compute and matched
   controls. Independent review checks correctness and provenance.
5. Promote the first well-defined question to the next unused EXP identifier;
   keep this intake as a cross-reference. Report negative results and publish
   runtime fixes in their corresponding upstream repositories.

Historical EXP-001 through EXP-003 remain scoped to their original runtime
and platform. No employer-internal data, internal machine details, private
logs or prompt content may be reused. Public hardware measurements require
explicit permission and an independent reproducible run. No cross-runtime
comparison or Qwen4 speedup is established here.
