## How it was made

- oMLX `quantize_oq_streaming`, level 3.5, enhanced (imatrix + least-squares refit + rounding refinement),
  Hadamard-rotated routed experts. The BF16 source is streamed one layer at a time.
- Calibration: oMLX's bundled `oqe_code_multilingual` set, 128 samples of 512 tokens; one imatrix shared by every arm
  compared in the selection below.
- The MTP head and the vision tower are kept.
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

## Memory budget

The release rule's budget for a 32 GB Mac is 75% of its memory, 24 GB. With `qwen4_ple_ssd_offload` on, the
sampled server RSS during cold 32K-token prompts (33,460 tokens) was 20.5 GB (median of three runs; highest 20.8 GB),
against 29.9 GB (highest 30.1 GB) with the table resident. RSS sampling can miss the true peak and counts mmap pages only once touched. The model has not been
run on a 32 GB Mac.
