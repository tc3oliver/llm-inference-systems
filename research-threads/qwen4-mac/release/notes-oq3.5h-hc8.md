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
