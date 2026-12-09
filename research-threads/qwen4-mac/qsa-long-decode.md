# How much of the long-context decode drop is the QSA path switch?

**Status (2026-12-09): graded 2026-12-05 (result below). The follow-on idea of grouping the gathered QSA projections was estimated in [`fusion-estimate-qsa-ple.md`](fusion-estimate-qsa-ple.md) at no-go (at most 0.6% per MTP depth 1 cycle); not built.**

Written 2026-12-05, before any run of this experiment.

## Question

Decode slows from 1K to 32K prompts on both checkpoints. Most of the slowdown happens
before 8K. Source: `data/raw/fusion-control/`, fused server, cold, 256 output tokens,
median decode tok/s:

| model | 1K | 8K | 32K | 1K to 8K | 8K to 32K |
|---|---|---|---|---|---|
| oQ4e | 117.6 | 105.9 | 104.0 | -9.9% | -1.8% |
| oQ4h-hc8 | 100.6 | 92.7 | 91.4 | -7.9% | -1.4% |

The last two columns are Derived. If attention cost grew smoothly with cache length, 24K
extra tokens should cost more than 7K. The opposite happens, which suggests a step
somewhere between 1K and 8K.

Reading oMLX 020e17c5 (`decode-path-map.md`) shows a candidate. The 10 QSA layers decode
through a fused dense arm while the cache holds at most the indexer budget, 2048 tokens,
and through a gathered sparse arm after that. The gathered arm runs about 20 launches per
layer against about 9. Among them, the q, k, v and indexer projections run as four separate
matmuls where the dense arm uses one (`V/language.py:2117` against `:2918`, with `V/` the
vendored `qwen4_exp` model under `omlx/patches/mlx_vlm_qwen4_exp_compat/`). This is Inferred
from code: no run has shown that the switch costs anything.

The question is how large a step decode takes where the QSA layers switch arms, and so how
much of the 1K-to-32K drop the gathered arm accounts for.

## Arms

A context sweep on one server build, with no code change: `config/12-context-sweep.yaml`.

- **Models.** oQ4e and oQ4h-hc8. MTP off, SSD N-gram Offload off, thinking off, 256 output
  tokens, cold cache.
- **Prompt lengths.** 1K, 1.5K, 2.5K, 4K, 8K and 32K.
- **Repeats.** Three, as `repeat_offset` rounds, run with
  `CONFIG=config/12-context-sweep.yaml scripts/model-pair.sh`, so the model order
  alternates each round and both arms share machine time.

The two cells at the boundary are placed for the whole decode, not only the prompt.

- **1.5K** is the last cell whose decode stays below the budget. Prompt plus 256 output
  tokens is about 1.95K by the template overhead seen before (1,133 server-counted tokens
  for a 1K request).
- **2.5K** is the first cell whose decode runs past the budget from its first token.

A nominal 2K cell would cross the boundary partway through its 256 tokens, which would
blur the step, so the sweep has none.

## Reading the result

- **Validity first.** Check each row against its server-counted `prompt_tokens`.
  - A 1.5K row counts only if `prompt_tokens + output_tokens` ≤ 2048.
  - A 2.5K row counts only if `prompt_tokens` ≥ 2052. The gathered arm engages once
    `(offset + 1) // 4 > 512`.
  - If either boundary cell has no valid row, the sweep does not answer the question.
- **The step** is median decode at 1.5K over median decode at 2.5K, minus 1, per model. To
  separate it from ordinary length cost, compare it with the drop from 2.5K to 4K, which is
  1.5K tokens further on the same arm.
- **Step of 3% or more, and larger than the 2.5K-to-4K drop:** the arm switch costs that
  much. A fork patch that reuses `_fused_prologue`'s grouped projection in the gathered
  decode is worth building and measuring.
- **Smooth decline:** a step below 3%, or no larger than the 2.5K-to-4K drop, means KV and
  attention length dominate. The patch is low priority.
- **Either way,** report what share of the 1K-to-32K drop the step accounts for (Derived).

The patch itself would go to the oMLX fork, not here. A step would show that the arm
switch costs time. It would not show that the four separate projections cause it, because
the gathered arm also adds indexer, pooling and gather work. Only the patch's own matched
pair can attribute it.

## Result

Recorded 2026-12-05. Source: `data/raw/context-sweep/`, 18 rows per model (three rounds of six
lengths), every row 256 output tokens, served by oMLX 46a31ded. Its gathered decode
(`_gathered_text_decode`) is the same code as at 020e17c5, at the same lines. Graded by
`scripts/grade/context_sweep.py`. Every boundary row is valid: 1.5K is 1,631 + 256 tokens, and
2.5K starts at 2,747. Decode tok/s, median:

| model | 1K | 1.5K | 2.5K | 4K | 8K | 32K | step 1.5K/2.5K | drop 2.5K/4K | verdict |
|---|---|---|---|---|---|---|---|---|---|
| oQ4e | 117.1 | 116.1 | 112.2 | 109.1 | 108.6 | 97.7 | 3.4% | 2.9% | step |
| oQ4h-hc8 | 101.1 | 100.0 | 96.8 | 94.5 | 94.4 | 86.2 | 3.2% | 2.4% | step |

- **Measured.** By the rule as written, both models take a step at the QSA block budget:
  3.4% for oQ4e and 3.2% for oQ4h-hc8. Each is above 3% and larger than the drop over the next
  1.5K tokens on the same arm.
- **Derived.** The step accounts for 20% of the 1K-to-32K drop on oQ4e (3.9 of 19.4 tok/s) and
  21% on oQ4h-hc8 (3.2 of 14.9).
- **The margin is thin for oQ4e.** Its step exceeds the comparison drop by 0.5 points.
  Without round 0, a diagnostic and not part of the predeclared rule, the oQ4e step is 3.3%
  against a 3.5% drop, which would read as smooth. For oQ4h-hc8 the verdict does not change
  without round 0 (3.3%).
- **Round 0 (Observed).** In all six oQ4h-hc8 cells, round 0 is the slowest repeat, below the next-slowest by at most 1.7 tok/s. Every cell's three repeats are within 1.9 tok/s of each other, and the oQ4h-hc8
  verdict holds without round 0, so this does not decide the oQ4h-hc8 result.
- **Observed, not explained.** The decline is not smooth beyond the step. Decode is flat from 4K
  to 8K (109.1 to 108.6 on oQ4e) and falls 10% from 8K to 32K. In `decode-fusion-control.md`,
  another session, oQ4e fell only 1.8% from 8K to 32K, ending at 104.0 against 97.7 here. The
  step test compares cells within one session, so this does not affect the verdict. It does mean
  the 1K-to-32K drop, and so the step's share of it, differ between sessions.
- **Not established.** That the four separate projections cause the step. The gathered arm also
  adds indexer normalization, pooling and the sparse gather.

**Next, by the reading rule.** Build the fork patch: in `_gathered_text_decode`
(`V/language.py:2117`), replace the four separate `q_proj`, `k_proj`, `v_proj` and
`index_qk_proj` calls with the grouped launch that `_fused_prologue` already uses
(`row_exact_qmv.quantized_linears_tiled`, `V/language.py:2926`). Then measure it as a matched
pair at 2.5K and 32K.

The expected gain is Inferred and probably small. The step is about 0.3 ms per token at oQ4e's
speed (1/112.2 − 1/116.1 s). The patch removes three launches in each of 10 QSA layers, 30 per
token. The shared-expert fold run (`oqh-residual-gap.md`) gained a net 0.4 to 1 µs per removed
launch. At that rate, 30 launches are 0.01 to 0.03 ms, a tenth of the step or less. That fold
also added work inside its fused launches, so its figure is not a bound on launch cost, and no
per-launch cost was measured. Even so, the four projections are unlikely to be most of the step.
The rest of the gathered arm (indexer normalization, pooling, the sparse gather) is the more
likely source, also Inferred. The patch is cheap to build and measure, but it should not be
expected to remove the step.
