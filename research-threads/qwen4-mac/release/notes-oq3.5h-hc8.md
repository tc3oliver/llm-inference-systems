## How it was made

- oMLX `quantize_oq_streaming`, level 3.5, enhanced (imatrix + least-squares refit + rounding refinement),
  Hadamard-rotated routed experts. The BF16 source is streamed one layer at a time.
- Calibration: oMLX's bundled `oqe_code_multilingual` set, 1024 samples of 512 tokens, the same count as oQ4e. 128
  were requested; expert-routing coverage stayed below oMLX's threshold, so its adaptive collection grew to its
  1024 cap. 12 of 31,488 routed experts received no calibration token. One imatrix is shared by every arm compared
  in the selection below.
- The MTP head and the vision tower are kept.
- Most of the size saving over oQ4e is not from 3-bit codes: 46% of the logical weights are oQh 4-bit at 4.02
  effective bits/weight, against 4.50 for affine 4-bit/group 64, because oQh stores one scale per row instead of a
  scale and bias per group of 64. Only 10% are at 3-bit (Derived, Storage formats table above).
- The comparison model `Qwen4-35B-A3B-oQ4e-mtp` in the tables is
  [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp), revision `1818a053`.
- Two local changes to oMLX `46a31ded` were applied for the build; the served model needs neither:
  1. The streamed refinement step loaded the tokenizer without `trust_remote_code`, so every Qwen4 oQe/oQh build
     failed at its last step. Submitted upstream as
     [jundot/omlx#5930](https://github.com/jundot/omlx/pull/5930), open at the time of writing.
  2. Decoder hyper-connection projections are held at 8-bit, group 64 (the `hc8` in the name). Without the floor
     the level-3.5 bit budget left 115 of 240 at 3-bit, below what oMLX's fused hyper-connection kernels accept,
     and the server logged that it fell back to the unfused path. They are 0.6% of the parameters.

## Why this arm

Four oQ3.5 arms were built from the same imatrix and scored on the same 32,704 KL positions against BF16, under a
decision rule written before measurement (in the repository below). Mean KL vs BF16 (lower is better):

| arm | mean KL | top-1 agreement |
|---|---|---|
| oQ3.5e | 0.0764 | 0.797 |
| oQ3.5h | 0.0660 | 0.819 |
| oQ3.5e-hc8 | 0.0730 | 0.804 |
| **oQ3.5h-hc8** (this) | **0.0630** | **0.827** |

oQ3.5h-hc8 is lower than oQ3.5e-hc8 in every text category and at least 10% lower overall, which is what the rule
requires before shipping the oMLX-only Hadamard arm over the more portable one.

## Speed against oQ4e

Matched in time: three rounds alternating which model goes first, MTP off, table resident, cold cache, 256 output
tokens, thinking off. Median of three.

| prompt tokens | TTFT s, this | TTFT s, oQ4e | decode tok/s, this | decode tok/s, oQ4e |
|---|---|---|---|---|
| 1,133 | 0.71 | 0.72 | 111.4 | 117.5 |
| 8,475 | 4.97 | 4.97 | 102.4 | 105.8 |
| 33,460 | 20.0 | 20.0 | 102.7 | 104.0 |

Prefill is the same; oQ4e decodes 1% to 5% faster, the gap narrowing as context grows. That oQh's rotated-code
kernels cost the decode difference is a plausible mechanism, not one isolated here. MTP was off in both arms; whether MTP closes the
gap against oQ4e with MTP is not measured.

## MTP speed

Decode tok/s, median of three rounds, every arm run once per round (matched in time). One request at a time, 256
output tokens, greedy, thinking off, table resident, warm prefix cache. Ratio is against MTP off in the same row.

| MTP setting | code 1K | code 8K | prose 1K | prose 8K |
|---|---|---|---|---|
| off | 109.0 | 102.1 | 109.2 | 102.4 |
| `mtp_fixed_depth: 1` | 133.7 (1.23x) | 122.0 (1.20x) | 119.5 (1.09x) | 110.5 (1.08x) |
| `mtp_fixed_depth: 2` | 148.6 (1.36x) | 121.7 (1.19x) | 118.4 (1.08x) | 106.3 (1.04x) |
| `mtp_fixed_depth: 3` | 127.9 (1.17x) | 106.1 (1.04x) | 99.5 (0.91x) | 97.9 (0.96x) |
| `mtp_adaptive_max_depth: 3` | 131.4 (1.21x) | 99.9 (0.98x) | 117.2 (1.07x) | 108.9 (1.06x) |

- **Recommended: `{"mtp_enabled": true, "mtp_fixed_depth": 1}`.** It was faster than MTP off in all four cases.
  Depth 2 was fastest on short code and no better elsewhere; depth 3 was slower than off on prose.
- The adaptive setting moved between rounds (0.98x to 1.21x on the same prompt), unlike the fixed depths, which
  repeated their acceptance exactly.
- oMLX merges settings updates, so a depth set earlier stays set. Fixed depth overrides adaptive; send
  `"mtp_adaptive_max_depth": null` or `"mtp_fixed_depth": null` to clear the one you are not using.
- MTP on adds about 0.3 to 0.6 GB of sampled RSS over off.
- Measured on this checkpoint only, at concurrency 1. Batched serving and longer outputs are not measured.

## Memory tiers

- **32 GB Mac, SSD N-gram Offload on.** 19.0 GB of weights stay resident (oQ4e: 22.4 GB), and the sampled server
  RSS at a 32K-token prompt was 20.5 GB (median of three; highest 20.8 GB), under the release rule's 24 GB budget (75% of 32 GB). macOS's
  default GPU memory limit on a 32 GB Mac may be lower than that; it was not checked, and the model was not run on a
  32 GB Mac.
- **48 GB Mac, table resident.** 75% of 48 GB is 36 GB. This checkpoint's 31.8 GB of weights leave about 4 GB for
  KV cache and buffers; oQ4e's 35.2 GB leave under 1 GB, so on 48 GB oQ4e would in practice need offload as well
  (Derived from file sizes; not run on a 48 GB Mac). With the table resident, decode on the test machine was 98 to
  109 tok/s against 94 to 105 with offload on (Speed below).
- **64 GB Mac or larger.** Both fit comfortably. If memory is not tight, oQ4e is closer to BF16 (mean KL 0.031 vs
  0.063, top-1 agreement 87.9% vs 82.7%).
  [tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) is oQ4e's
  size with mean KL 0.028, but decodes 12% to 14% slower than oQ4e.
