# How much of the long-context decode drop is the QSA path switch?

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
