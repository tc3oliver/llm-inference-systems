# Is fusing the gathered QSA projections, the PLE epilogue or the QSA dense leftovers worth 3%?

**Status (2026-12-09): no-go on all three items, an estimate read from code with nothing built; cited by [`decode-path-map.md`](decode-path-map.md) items 3 to 5.**

Written 2026-12-08 (task T36). An estimate read from code, with nothing built or run. It covers items 3 to 5 of
[`decode-path-map.md`](decode-path-map.md). Labels follow [`EVIDENCE.md`](../../EVIDENCE.md). `V/` is the vendored
`qwen4_exp` model under `omlx/patches/mlx_vlm_qwen4_exp_compat/`, as in the map.

**Verdict: no-go on all three.** Even with a per-launch cost chosen to favour each item, the most any of them saves is 1.5%
of an MTP-off token and 0.6% of an MTP depth 1 cycle, the production setting. The 3% bar is far off (Derived, below).

## 1. Code now (Observed in code)

- **Revisions read.** The map was written at `020e17c5`. I re-read the staged production build's upstream base `546aa681` and upstream
  `main` at `8572d09a` (2026-12-08). The vendored `qwen4_exp` directory has no diff between them, so the line numbers
  below hold for both.
- **None of the three is fused.**
  - Item 3: `_gathered_text_decode` (`V/language.py:2154`) still calls `q_proj`, `k_proj`, `v_proj` and
    `indexer.index_qk_proj` separately (`:2163-2167` and `:2176`). `_fused_prologue`'s grouped launch (`:3071`, `:3079`) is used
    only on the dense arm.
  - Item 4: the PLE layer (`:5302-5357`) runs the key and value projections separately, then the eager gate chain (sum,
    divide, sign, sqrt, maximum, abs, sigmoid, multiply), `norm_conv` and the short conv. No oMLX patch replaces it.
  - Item 5: `_fused_forward` (`:3112`) still takes the gate sigmoid as its own MLX op (`:3144`) next to
    `dense_sdpa_gate`, with the cache appends separate. Its docstring counts them.
- **Open upstream PRs.** Listed with the pulls API on 2026-12-08. None targets these sites by title. #6161 ("sparse QSA
  rank-3") touches QSA and was not read.

## 2. Which path production actually runs (Observed in code, the decisive point)

Production serves MTP fixed depth 1. A cycle is one verify window of two rows through the 40 target layers, plus one
MTP draft step. The draft is a single `full_attention` layer per the checkpoint's `mtp.layer_types`, so it is a QSA layer.

- **Item 3 is not on the target model's hot path at MTP depth 1.** `_gathered_text_decode_eligible` requires
  `not target_verify` (`:1993`). Past the 2,048-token budget a verify window goes to `_row_exact_gathered_verify`
  (`:2250`). That path already sends q, k and v through `_target_verify_linears` (`:2263`), which in a row-exact armed
  forward is `row_exact_qmv.quantized_linears` (`omlx/patches/mlx_vlm_mtp/qwen35_verify_linear.py`). The indexer
  projection stays separate (`:2274`).
- **What remains for item 3.** The MTP draft's one QSA layer runs `_gathered_text_decode` once the cache passes the
  budget, which is 3 removable launches per cycle. The analogue in verify would be folding `index_qk_proj` into the
  q/k/v group, up to 1 launch × 10 layers per cycle.
- **Items 4 and 5 run once per target forward.** Item 4 runs in layer 1. Item 5 runs while the cache is at most 2,048:
  `_fused_rows` admits row-exact verify windows (`:2901-2903`), so the dense arm serves verify too.

## 3. Saved time (Derived; the per-launch cost is Inferred)

No per-launch cost has been measured on this machine. Two figures from `data/` bound it:
- **Low, 0.4 to 1 µs.** The net gain per removed launch of the shared-expert fold in [`oqh-residual-gap.md`](oqh-residual-gap.md).
  That fold also added work, so this is not a bound.
- **High, 3.0 µs.** The step at the QSA budget is 0.33 ms per token on oQ4h-hc8 (1/96.8 − 1/100.0 s, 1.5K against 2.5K,
  `data/raw/context-sweep/`, [`qsa-long-decode.md`](qsa-long-decode.md)). The gathered arm adds about 110 launches per
  token over the dense arm (map: about 27 against 16 per QSA layer, × 10). If the whole step were launch overhead and no
  indexer, pooling or gather work, that is 3.0 µs per launch. It is a ceiling: the arm's extra work is real, so the
  true cost per launch is lower.

Step times: 10.3 ms per MTP-off token at 2.5K and 9.9 ms at 1K (oQ4h-hc8, context sweep). About 16.4 ms per MTP depth 1
cycle at 32K (oQ3.5h-hc8-ple2, `../qwen4-compression/data/raw/gdn-uniform-ple2-32k/`; no oQ4h-hc8 MTP-on long-context
cycle time is recorded, but the same family is close enough for a 3% test).

| item | launches removed | MTP off: µs per token, share | MTP depth 1: µs per cycle, share | vs 3% |
|---|---|---|---|---|
| 3. grouped projections in gathered decode (>2K) | 30 per token (+ about 20 if the indexer pre-ops fold too) | 12 to 150, at most 1.5% | draft layer 3, verify analogue 10: at most 39, 0.24% | **no-go** |
| 4. PLE epilogue (once per forward) | 12 to 15 | 5 to 45, at most 0.45% | 5 to 45, at most 0.28% | **no-go** |
| 5. QSA dense leftovers (≤2K) | 20 to 30 per forward | 8 to 90, at most 0.9% (of 9.9 ms) | 8 to 90, at most 0.6% (of about 14.5 ms at 1K) | **no-go** |

The ranges run from the low figure on the fewest launches to the ceiling on the most. Items 3 and 5 never run in the
same step: one is above 2K, the other at or below it. So the most a step can gain is items 3 and 4 together, at most
1.9% MTP-off and 0.5% per MTP depth 1 cycle, and only at the ceiling, which assumes the gathered arm does no work.

## Not established

- The real per-launch cost. A microbenchmark of chained small launches, in the style of `tools.qwen4_profile`
  block_chain, would replace the bounds. It does not change the verdict unless the cost is above about 3 µs, the
  ceiling above.
- Whether the QSA-budget step exists at MTP depth 1. The context sweep was MTP-off only.
- What makes up the rest of the gathered step: indexer normalization, pooling and the sparse gather. Of the 0.33 ms, at
  most about 0.09 ms (30 launches at the ceiling) is item 3. The remainder is not attributed, and it is the larger lever
  if the step is pursued.
