## KL by category

Same 32,704 positions and BF16 reference for both (top-64 plus a tail bucket, a lower bound on full KL). The 2-bit table costs the most on tool-call JSON and wikitext; its worst-case (p99) drift grows in every category.

| category | mean KL, this | mean KL, base | p99, this | p99, base | top-1, this | top-1, base |
|---|---|---|---|---|---|---|
| code | 0.0090 | 0.0073 | 0.120 | 0.095 | 0.962 | 0.965 |
| prose (generated word sequences) | 0.0257 | 0.0207 | 0.173 | 0.126 | 0.702 | 0.717 |
| tool-call JSON | 0.0273 | 0.0120 | 0.488 | 0.142 | 0.920 | 0.931 |
| wikitext | 0.1070 | 0.0728 | 1.234 | 0.803 | 0.866 | 0.886 |
| **all** | 0.0422 | 0.0282 | 0.583 | 0.369 | 0.862 | 0.875 |

## Tasks against the 4-bit-table build

Same task, seed and settings for both (greedy, thinking off); intervals are 95% Wilson. Long-context tool use scores each of four tool-call turns after a long filler context.

| task | this | 4-bit table | n |
|---|---|---|---|
| tool calling | 0.950 [0.910, 0.973] | 0.950 [0.910, 0.973] | 200 |
| GSM8K | 0.985 [0.957, 0.995] | 0.970 [0.936, 0.986] | 200 |
| HumanEval+ | 0.890 [0.833, 0.929] | 0.915 [0.862, 0.948] | 164 |
| long-context tool use (56,887 to 57,172 tokens, 4 turns) | 1.000 | 0.970 | 100 |
| vision (synthetic images) | 44/60 | 44/60 | 60 |

## Speed against the 4-bit-table build

Matched in time: three rounds with the arm order rotating, table resident, cold cache, 256 output tokens, thinking off, median of three.

| cell | TTFT s, this | TTFT s, 4-bit table | decode tok/s, this | decode tok/s, 4-bit table |
|---|---|---|---|---|
| 1K, MTP off | 0.70 | 0.71 | 99.5 | 99.5 |
| 8K, MTP off | 5.00 | 5.00 | 93.6 | 93.4 |
| 32K, MTP off | 20.10 | 20.10 | 89.8 | 90.6 |
| 1K, MTP depth 1 | 0.73 | 0.72 | 143.6 | 142.1 |
| 8K, MTP depth 1 | 5.21 | 5.22 | 125.7 | 126.3 |
| 32K, MTP depth 1 | 20.93 | 21.03 | 113.3 | 111.9 |

## MTP speed

MTP at depth 1 gives 1.44x (1K), 1.34x (8K), 1.26x (32K) the decode speed of MTP off on this checkpoint. Use `{"mtp_enabled": true, "mtp_fixed_depth": 1}`.
## Smaller Macs

Emulated on the 64 GB test machine by pinning oMLX's memory guard (`--memory-guard-gb`) to two thirds of the target
Mac's RAM. One 32K-token cold request per run, 256 output tokens, MTP off, three runs per cell.

| emulated Mac (cap) | SSD N-gram Offload on | offload off |
|---|---|---|
| 48 GB (32 GB cap) | 3 of 3 completed, 20 s to first token, 83.4 tok/s | 3 of 3 completed, 47 to 58 s to first token, 91.2 tok/s |
| 32 GB (21 GB cap) | does not load: oMLX reports the model does not fit; use oQ3.5h-hc8-ple2 | does not load |

On a 48 GB Mac, turn SSD N-gram Offload on.

## How it was made

Name key: **h** = Hadamard-rotated experts, **hc8** = hyper-connection projections kept at 8-bit, **ple2** = the n-gram (PLE) embedding table at 2 bits, **mtp** = multi-token prediction head included.

- [tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) with its n-gram table requantized from the
  BF16 source to 2-bit affine, group 32 (oMLX's table layout, one bit width lower). The table is looked up by token id, so its width
  does not change compute: speed matches oQ4h-hc8.
- Every other tensor is the same bytes as oQ4h-hc8: 2,875 non-table tensors were compared by SHA-256, none differ.
- The KL, task, speed and memory numbers here, and the method, are in
  [`ple-precision.md`](https://github.com/tc3oliver/llm-inference-systems/blob/research/qwen4-mac/research-threads/qwen4-compression/ple-precision.md) and its `data/` folder.
## Smaller Macs

Emulated on the 64 GB test machine by pinning oMLX's memory guard (`--memory-guard-gb`) to two thirds of the target
Mac's RAM. One 32K-token cold request per run, 256 output tokens, MTP off, three runs per cell.

| emulated Mac (cap) | SSD N-gram Offload on | offload off |
|---|---|---|
| 48 GB (32 GB cap) | 3 of 3 completed, 20 s to first token, 83.4 tok/s | 3 of 3 completed, 47 to 58 s to first token, 91.2 tok/s |
| 32 GB (21 GB cap) | does not load: oMLX reports the model does not fit; use oQ3.5h-hc8-ple2 | does not load |

On a 48 GB Mac, turn SSD N-gram Offload on.

## How it was made

Name key: **h** = Hadamard-rotated experts, **hc8** = hyper-connection projections kept at 8-bit, **ple2** = the n-gram (PLE) embedding table at 2 bits, **mtp** = multi-token prediction head included.

- [tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) with its n-gram table requantized from the
  BF16 source to 2-bit affine, group 32 (oMLX's table layout, one bit width lower). The table is looked up by token id, so its width
  does not change compute: speed matches oQ4h-hc8.
- Every other tensor is the same bytes as oQ4h-hc8: 2,875 non-table tensors were compared by SHA-256, none differ.
- The KL, task, speed and memory numbers here, and the method, are in
  [`ple-precision.md`](https://github.com/tc3oliver/llm-inference-systems/blob/research/qwen4-mac/research-threads/qwen4-compression/ple-precision.md) and its `data/` folder.
