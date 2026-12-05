## How it was made

- oMLX `quantize_oq_streaming`, level 4, enhanced (imatrix + least-squares refit + rounding refinement),
  Hadamard-rotated routed experts. The BF16 source is streamed one layer at a time.
- Calibration: oMLX's bundled `oqe_code_multilingual` set, 1024 samples of 512 tokens (the same count as oQ4e), from
  the same imatrix cache as
  [tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp).
- The MTP head and the vision tower are kept.
- The size matches oQ4e's because the bits are spent differently, not saved: at level 4 oQh stores a scale and bias
  per group of 128 (4.25 effective bits/weight at 4-bit), and the budget that leaves over oQ4e's affine 4-bit/group 64
  (4.50) moves 13.7% of the weights to 5-bit (Derived, Storage formats table above).
- The comparison model `Qwen4-35B-A3B-oQ4e-mtp` in the tables is
  [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp), revision `1818a053`.
- Two local changes to oMLX `46a31ded` were applied for the build; the served model needs neither:
  1. The streamed refinement step loaded the tokenizer without `trust_remote_code`, so every Qwen4 oQe/oQh build
     failed at its last step. Submitted upstream as
     [jundot/omlx#5930](https://github.com/jundot/omlx/pull/5930), open at the time of writing.
  2. Decoder hyper-connection projections are held at 8-bit, group 64 (the `hc8` in the name), the widths oMLX's
     fused hyper-connection kernels accept. They are 0.6% of the parameters.

## KL by category

Same 32,704 positions and BF16 reference for both (top-64 plus a tail bucket, a lower bound on full KL).

| category | this | oQ4e |
|---|---|---|
| code | 0.0073 | 0.0070 |
| prose (generated word sequences) | 0.0207 | 0.0227 |
| tool-call JSON | 0.0120 | 0.0155 |
| wikitext | 0.0728 | 0.0778 |
| **all** | **0.0282** | **0.0308** |

The release rule, written before this checkpoint was built, allowed publishing at a mean KL up to 1.10 x oQ4e's and
allows the phrase "closer to BF16 than oQ4e" only if every category is lower. Code is not, so the card does not say it.

## Speed against oQ4e

Matched in time: three rounds alternating which model goes first, MTP off, table resident, cold cache, 256 output
tokens, thinking off. Median of three.

| prompt tokens | TTFT s, this | TTFT s, oQ4e | decode tok/s, this | decode tok/s, oQ4e |
|---|---|---|---|---|
| 1,133 | 0.71 | 0.70 | 101.2 | 117.7 |
| 8,475 | 5.00 | 4.97 | 92.9 | 105.9 |
| 33,460 | 20.08 | 20.0 | 91.4 | 104.0 |

oQ3.5h-hc8, whose oQh weights carry one scale per row, decoded 1% to 5% slower than oQ4e in the same kind of pair
(Measured, a separate session). That this checkpoint's grouped scales are what costs the rest is **Inferred** and not
isolated. Timed alone, one layer's routed experts take 6% to 17% longer than oQ4e's (Measured, four layers,
[`expert-microbench.jsonl`](https://github.com/tc3oliver/llm-inference-systems/blob/research/qwen4-mac/research-threads/qwen4-mac/data/profile/expert-microbench.jsonl); its down projection is also 5-bit in three of them), which covers only part
of a 12% to 14% gap. The served build also fuses oQ4e's routed-expert block into two launches and leaves oQh layers
on the unfused path (read from the oMLX source). In a matched control, oQ4e with that fusion disabled recovered
83% to 93% of the gap, and this checkpoint did not move (Measured,
[`decode-fusion-control.md`](https://github.com/tc3oliver/llm-inference-systems/blob/research/qwen4-mac/research-threads/qwen4-mac/decode-fusion-control.md)): the skipped fusion accounts for most of the gap on
oQ4e's side. Not reconciled: oQ3.5h-hc8 skips the same fusion and trails oQ4e by only 1% to 5%; its smaller weights
and per-row scales are plausible reasons, and no control here separates them.

## MTP speed

Decode tok/s, median of three rounds, every arm run once per round (matched in time). One request at a time, 256
output tokens, greedy, thinking off, table resident, warm prefix cache. Ratio is against MTP off in the same row.

| MTP setting | code 1K | code 8K | prose 1K | prose 8K |
|---|---|---|---|---|
| off | 100.7 | 95.2 | 100.9 | 95.7 |
| `mtp_fixed_depth: 1` | 131.7 (1.31x) | 126.9 (1.33x) | 117.9 (1.17x) | 108.6 (1.13x) |
| `mtp_fixed_depth: 2` | 142.3 (1.41x) | 130.5 (1.37x) | 111.8 (1.11x) | 103.8 (1.08x) |
| `mtp_fixed_depth: 3` | 125.9 (1.25x) | 116.2 (1.22x) | 96.7 (0.96x) | 88.7 (0.93x) |
| `mtp_adaptive_max_depth: 3` | 130.4 (1.30x) | 128.6 (1.35x) | 110.9 (1.10x) | 107.0 (1.12x) |

- **Recommended: `{"mtp_enabled": true, "mtp_fixed_depth": 1}`.** It was faster than MTP off in all four cases, by
  13% to 33%. Depth 2 was fastest on code and slower than depth 1 on prose; depth 3 was slower than off on prose.
- Acceptance at depth 1 was 0.80 to 0.82 on code and 0.66 to 0.67 on prose (server MTP log).
- oMLX merges settings updates, so a depth set earlier stays set. Fixed depth overrides adaptive; send
  `"mtp_adaptive_max_depth": null` or `"mtp_fixed_depth": null` to clear the one you are not using.
- MTP on adds about 0.2 GB of sampled RSS over off.
- Against oQ4e, matched in time, both at `mtp_fixed_depth: 1` (Measured,
  [`oqh-fusion-fix.md`](https://github.com/tc3oliver/llm-inference-systems/blob/research/qwen4-mac/research-threads/qwen4-mac/oqh-fusion-fix.md), stock rows): this checkpoint decoded 134.4 vs 152.9 tok/s on code
  at 1K, 128.7 vs 140.8 on code at 8K, 118.8 vs 135.9 on prose at 1K and 109.1 vs 127.5 on prose at 8K, 9% to 14%
  slower. MTP does not close the gap to oQ4e.
- Concurrency 1 only. Batched serving and longer outputs are not measured.

## Memory tiers

Memory needs are oQ4e's, from file sizes (Derived; the test machine is 64 GB, 48 and 32 GB Macs were not run):

- **64 GB Mac**: the table can stay resident (35.2 GB of weights).
- **48 GB Mac**: use SSD N-gram Offload; 22.4 GB of weights stay resident, well under the 36 GB that 75% of 48 GB allows.
- **32 GB Mac**: 22.4 GB of weights leaves little of a 24 GB budget for KV cache. Use
  [tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp)
  (19.0 GB resident) instead.
