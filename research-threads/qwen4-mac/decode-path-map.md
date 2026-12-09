# Qwen4-35B-A3B decode path in oMLX: what is fused and what is not

**Status (2026-12-09): a code map, not a measurement, and written at `020e17c5`. Since then: item 1 (fused routed experts for oQh) was measured in [`oqh-fusion-fix.md`](oqh-fusion-fix.md); items 3 to 5 were estimated at no-go in [`fusion-estimate-qsa-ple.md`](fusion-estimate-qsa-ple.md) (at most 1.5% of an MTP-off token, 0.6% of a depth-1 cycle); item 2 saves nothing on hc8 checkpoints. On the staged build oQ4e decodes faster than oQ4h-hc8 ([`oqh-vs-oqe-staged-build.md`](oqh-vs-oqe-staged-build.md)). No fusion item here is pending.**

Written 2026-12-05. Read from code at oMLX 020e17c5 (upstream main); launch counts are
estimated, not traced. Nothing here was run, so none of it is a measurement. It is a map
for choosing what to measure next.

Paths are relative to the oMLX repository. `V/` stands for the vendored model,
`omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/`. Counts are for one
bf16 token at batch one (B=1, T=1).

## Model shape

40 layers: 30 GDN (gated delta) and 10 QSA (sparse attention with an indexer). Four
hyper-connection (HC) streams of width 2048 with a low rank of 256, so each layer has two
HC modules (before attention and before the MLP). Each MoE block has 256 routed experts,
top-8, plus a shared expert with its gate. The PLE n-gram embedding sits in layer 1. One
MTP layer drafts when MTP is on.

An oQh checkpoint rotates only the routed experts (`omlx/oqh/targets.py`, the `QWEN4_EXP`
scheme). Attention, GDN, the shared expert and HC stay affine, so they take the same paths
as on oQ4e.

## One layer, in order

`Qwen4ExpDecoderLayer.__call__`, `V/language.py:4825`.

| step | path | launches, affine | launches, oQh | when the fused path applies |
|---|---|---|---|---|
| PLE (layer 1 only) | `Qwen4ExpPLELayer.__call__`, `V/language.py:4747`: n-gram ids, shard gather (`V/language.py:3980`), key and value projections, three norms, an eager gate chain (multiply, sum, divide, sign, sqrt, max, abs, sigmoid, multiply), short conv | ~20-25 | same | no fused path |
| attention HC | `Qwen4ExpGatedResidual.__call__`, `V/language.py:3064`, then `hc_fused.fused_forward` with the previous block's residual write folded into the stream norm; the two-launch variant (`V/hc_fused.py:958`) holds at width 2048, rank 256 | 2 | 2 | four streams, affine group size 32 or 64, 4/5/6/8-bit projections, at most 16 rows, matching dtype. MTP does not gate it |
| GDN (30 layers) | `omlx/patches/qwen35_gdn_prework.py:2005`: the four input projections as one quantized matvec, one step kernel (prework, recurrence, norm and gate; `:1131`), the output matvec | 3 | 3 | the four input projections share bits and group size; affine, group size 32/64/128; not a verify call |
| QSA, cache ≤ 2048 (10 layers) | `_fused_forward`, `V/language.py:2959`: four projections in one launch (`_fused_prologue`, `:2918`), q/k norms and MRoPE in one, indexer and KV appends (~3), gate sigmoid, dense SDPA with the gate (2), `o_proj` | ~9 | ~9 | one row, causal mask, `QSAKVCache` |
| QSA, cache > 2048 | `_gathered_text_decode`, `V/language.py:2117`: q, k, v and the indexer projection as four separate quantized matmuls (`:2127-2141`), q/k norms and MRoPE in one, indexer norm, RoPE, append and pooling, the gathered sparse SDPA, sigmoid and multiply, `o_proj` | ~20 | ~20 | checked first in `__call__` (`V/language.py:2631`), once the cache passes the indexer budget (2048, `V/config.py`) |
| MLP HC | as the attention HC | 2 | 2 | as above |
| MoE | affine: `omlx/patches/qwen35_moe_routed_decode.py:987`. A router gemv, then gate+up with the top-k selection and the shared expert and its gate folded in, then down with the combine. oQh: no plan, so the router fallback in `omlx/patches/qwen35_moe_router.py:783` runs instead. It takes a gate matmul, softmax and top-k, then `_FusedSwitchGLU` (`omlx/oqh/runtime.py:96`): a rotation, gate and up `gather_qmm`, `act_pair_had` and down `gather_qmm`. The shared expert adds ~4 launches, its gate 1 and the combine 1 | 3 | ~14 | affine: stock `QuantizedSwitchLinear` experts, top-k 8 or 10, one bf16/fp16 token |

## Whole model, per token

These are estimates from the code, at batch one with MTP off.

| | cache ≤ 2048 | cache > 2048 (e.g. 32K) |
|---|---|---|
| GDN layer | ~10 | ~10 |
| QSA layer | ~16 | ~27 |
| fixed: embedding and stream tile 2, PLE ~22, final mixer 2, `lm_head` 1, sampling ~3 | ~30 | ~30 |
| **total, affine (oQ4e)** | **~490** | **~600** |
| **total, oQh** | **~930** | **~1040** |

oQh adds about 11 launches in each of the 40 MoE layers.

With MTP on, each draft token adds the MTP head. That is input fusion (~5), one decoder
layer (~16-27), the mixer, `lm_head` and sampling, about 30-40 launches. The verify forward
runs window variants at roughly the cost of one decode step. On oQh the verify MoE falls
back to the verifier's composed block, about 15 launches per layer. Two of them bind the
whole stacked expert tensors and so end a command buffer (docstring of
`qwen35_moe_routed_decode.py`).

## Two questions

**(a) Does the shared expert get its own launches, separate from the routed block?**

- **Affine:** no. `_shared_formats` (`qwen35_moe_routed_decode.py:647`) folds the shared
  expert and its gate into the two expert launches. It requires a `Qwen3_5MLP` built from
  `nn.QuantizedLinear`, which affine Qwen4 checkpoints meet.
- **oQh:** yes. `_build_plan` (`:685`) rejects `OqhAffineSwitchLinear`, so the whole block
  takes the router fallback. There the shared expert runs as about 4 launches, its gate as
  1, and the combine as 1 more.

The shared expert is plain affine in an oQh checkpoint. A plan that accepted an oQh routed
format could therefore fold it unchanged.

**(b) With MTP on, which fused paths are disabled, and why?**

- **What is disabled.** Two paths:
  - the exact hybrid projection is never installed (`V/qwen4_exp.py:336`);
  - the compiled HC `_forward` is skipped (`V/language.py:3108` and `:3121`, both
    `not get_mtp_runtime().enabled`).
- **What is not disabled.** `hc_fused` itself is not MTP-gated. Both disabled paths sit
  behind it in the dispatch (`V/language.py:3072`, `:3087`), so they matter only when
  `hc_fused` rejects the HC projections, for example 3-bit or group-size-128 HC. In that case
  MTP sends every HC to the eager `_forward`, about 10 or more launches each, 81 times per
  token. On the hc8 checkpoints the HC projections are 8-bit, so `hc_fused` serves them
  and MTP costs nothing there.
- **Why (Inferred).** This comes from the log line "Skipped ... while Lightning MTP target
  verification is enabled" and the `target_verify` guards. Both paths are one-token
  arithmetic that a multi-row verify does not reproduce. If decode used them, a serial
  decode step would no longer be bit-identical to the matching verify row.

## Fusion candidates not done at 020e17c5

(Status 2026-12-09: item 1 measured in `oqh-fusion-fix.md`; items 3 to 5 estimated no-go in `fusion-estimate-qsa-ple.md`. The list below is as written.)

These are ranked by launches saved per token, estimated from code. Open pull requests come
from the GitHub pulls API on `jundot/omlx`, as of 2026-12-05.

1. **Fused routed experts for oQh, with the shared expert folded in.**
   - Saves: about 11 × 40 ≈ 440 at decode, plus about 15 → 2-3 per MoE layer in verify.
   - Where: `omlx/patches/qwen35_moe_routed_decode.py:685` (the type gate in `_build_plan`),
     the fallback at `omlx/patches/qwen35_moe_router.py:783`, and `omlx/oqh/runtime.py:96`.
   - Upstream: open as PR #5998; `oqh-fusion-fix.md` measures it.
2. **The HC fallback when `hc_fused` is ineligible.**
   - Saves: about 8 × 81 ≈ 650, and it is worst with MTP on.
   - Where: `V/language.py:3108` and `:3121`, `V/qwen4_exp.py:336`.
   - Upstream: PR #6000 (open when this was written, merged 2026-12-06) pins HC projections to 8-bit group-size-64, so they stay
     eligible. It saves nothing on hc8 checkpoints, which are eligible already.
3. **One grouped projection in the gathered QSA decode past 2048 tokens.**
   - Saves: 3 × 10 = 30, and perhaps another ~20 from the indexer pre-ops.
   - What: reuse `_fused_prologue`'s single `quantized_linears_tiled` launch
     (`V/language.py:2918`) in place of the four separate matmuls at `:2127-2141`.
   - Upstream: no open PR. PRs #5984 and #5953 change verify, not single-row decode.
   - Predeclared in `qsa-long-decode.md`.
4. **The PLE gating epilogue (`V/language.py:4765-4796`).**
   - Saves: about 12-15, once per token.
   - What: pair the key and value projections into one matvec, and fold the ~9 eager gate
     ops and the conv norm into one kernel.
   - Upstream: no open PR. PR #5982 streams a GGUF PLE table and is unrelated.
5. **Leftovers in the QSA dense arm (`V/language.py:2985-2995`).**
   - Saves: about 2-3 × 10 = 20-30.
   - What: fold the gate sigmoid into `dense_sdpa_gate`, and merge the K/V and indexer
     appends.
   - Upstream: no open PR.

## Limitations

- **Not established.** A launch saved is not a known number of microseconds saved. Most of
  these launches are short and dependent, but their cost was not timed here.
- The shared expert's ~4 launches assume stock mlx-vlm `Qwen3_5MLP`. If SwiGLU compiles
  together with the up multiply, it is 3.
- The gathered QSA decode kernel sequence was not counted kernel by kernel (6 to 8 assumed).
- The bodies of PR #5998 and #6011 were not read for this map.
