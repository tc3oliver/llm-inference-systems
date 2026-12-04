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

The card describes a multimodal MoE with a 35B backbone (3B active),
additional 20B n-gram embeddings and 2B MTP parameters, 40 layers with
Gated DeltaNet and Qwen Sparse Attention in a 3:1 pattern, and a native
1,048,576-token context. These are publisher specifications, not local
measurements. The vLLM recipe describes native NVFP4 KV cache and FP8
indexer state, with different hardware-specific paths. Record immutable
checkpoint and runtime revisions before executing; no revision is pinned yet.

The release documentation names vLLM, SGLang and local runtimes including
llama.cpp and mlx-vlm. The vLLM AMD recipe names MI350X/MI355X, not gfx942;
this is a documentation gap, not proof of incompatibility. Check actual
operator support, precision and fallback routes on authorized hardware.
Do not assume oMLX has support merely because MLX has a model conversion.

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
