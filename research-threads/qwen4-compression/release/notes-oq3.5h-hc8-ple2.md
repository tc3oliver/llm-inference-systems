## KL by category

Same 32,704 positions and BF16 reference for both (top-64 plus a tail bucket, a lower bound on full KL). The 2-bit table costs the most on tool-call JSON and wikitext; its worst-case (p99) drift grows in every category.

| category | mean KL, this | mean KL, base | p99, this | p99, base | top-1, this | top-1, base |
|---|---|---|---|---|---|---|
| code | 0.0179 | 0.0171 | 0.228 | 0.194 | 0.949 | 0.948 |
| prose (generated word sequences) | 0.0556 | 0.0537 | 0.240 | 0.213 | 0.612 | 0.620 |
| tool-call JSON | 0.0322 | 0.0230 | 0.456 | 0.294 | 0.907 | 0.908 |
| wikitext | 0.1791 | 0.1583 | 2.002 | 1.763 | 0.821 | 0.832 |
| **all** | 0.0712 | 0.0630 | 0.983 | 0.780 | 0.822 | 0.827 |

## Tasks against the 4-bit-table build

Same task, seed and settings for both (greedy, thinking off); intervals are 95% Wilson. Long-context tool use scores each of four tool-call turns after a long filler context.

| task | this | 4-bit table | n |
|---|---|---|---|
| tool calling | 0.920 [0.874, 0.950] | 0.920 [0.874, 0.950] | 200 |
| GSM8K | 0.970 [0.936, 0.986] | 0.980 [0.950, 0.992] | 200 |
| HumanEval+ | 0.896 [0.840, 0.934] | 0.890 [0.833, 0.929] | 164 |
| long-context tool use (56,887 to 57,172 tokens, 4 turns) | 0.990 | 1.000 | 200 |
| vision (synthetic images) | 50/60 | 45/60 | 60 |

## Speed against the 4-bit-table build

Matched in time: three rounds with the arm order rotating, table resident, cold cache, 256 output tokens, thinking off, median of three.

| cell | TTFT s, this | TTFT s, 4-bit table | decode tok/s, this | decode tok/s, 4-bit table |
|---|---|---|---|---|
| 1K, MTP off | 0.71 | 0.71 | 106.4 | 106.6 |
| 8K, MTP off | 4.98 | 4.98 | 101.5 | 101.4 |
| 32K, MTP off | 20.01 | 20.02 | 98.7 | 98.2 |
| 1K, MTP depth 1 | 0.72 | 0.73 | 147.3 | 140.9 |
| 8K, MTP depth 1 | 5.16 | 5.18 | 125.6 | 128.0 |
| 32K, MTP depth 1 | 20.84 | 20.90 | 111.5 | 112.5 |

## MTP speed

MTP at depth 1 gives 1.38x (1K), 1.24x (8K), 1.13x (32K) the decode speed of MTP off on this checkpoint. Use `{"mtp_enabled": true, "mtp_fixed_depth": 1}`.
## Smaller Macs

Emulated on the 64 GB test machine by pinning oMLX's memory guard (`--memory-guard-gb`) to two thirds of the target
Mac's RAM. One 32K-token cold request per run, 256 output tokens, MTP off, three runs per cell.

| emulated Mac (cap) | SSD N-gram Offload on | offload off |
|---|---|---|
| 48 GB (32 GB cap) | 3 of 3 completed, 20 s to first token, 95.6 tok/s | 3 of 3 completed, 20 s to first token, 103.7 tok/s |
| 32 GB (21 GB cap) | 3 of 3 completed, 48 to 80 s to first token, 94.8 tok/s | 3 of 3 completed, 56 to 81 s to first token, 94.8 tok/s |

Under the 21 GB cap the machine is short of memory and the first token is slow; oQ3.5h-hc8 under the same cap took 49 to 60 s
and completed 2 of 3 with offload on.

## How it was made

Name key: **h** = Hadamard-rotated experts, **hc8** = hyper-connection projections kept at 8-bit, **ple2** = the n-gram (PLE) embedding table at 2 bits, **mtp** = multi-token prediction head included.

- [tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp) with its n-gram table requantized from the
  BF16 source to 2-bit affine, group 32 (oMLX's table layout, one bit width lower). The table is looked up by token id, so its width
  does not change compute: speed matches oQ3.5h-hc8.
- Every other tensor is the same bytes as oQ3.5h-hc8: 2,995 non-table tensors were compared by SHA-256, none differ.
- The KL, task, speed and memory numbers here, and the method, are in
  [`ple-precision.md`](https://github.com/tc3oliver/llm-inference-systems/blob/research/qwen4-mac/research-threads/qwen4-compression/ple-precision.md) and its `data/` folder.
## Smaller Macs

Emulated on the 64 GB test machine by pinning oMLX's memory guard (`--memory-guard-gb`) to two thirds of the target
Mac's RAM. One 32K-token cold request per run, 256 output tokens, MTP off, three runs per cell.

| emulated Mac (cap) | SSD N-gram Offload on | offload off |
|---|---|---|
| 48 GB (32 GB cap) | 3 of 3 completed, 20 s to first token, 95.6 tok/s | 3 of 3 completed, 20 s to first token, 103.7 tok/s |
| 32 GB (21 GB cap) | 3 of 3 completed, 48 to 80 s to first token, 94.8 tok/s | 3 of 3 completed, 56 to 81 s to first token, 94.8 tok/s |

Under the 21 GB cap the machine is short of memory and the first token is slow; oQ3.5h-hc8 under the same cap took 49 to 60 s
and completed 2 of 3 with offload on.

## How it was made

Name key: **h** = Hadamard-rotated experts, **hc8** = hyper-connection projections kept at 8-bit, **ple2** = the n-gram (PLE) embedding table at 2 bits, **mtp** = multi-token prediction head included.

- [tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp) with its n-gram table requantized from the
  BF16 source to 2-bit affine, group 32 (oMLX's table layout, one bit width lower). The table is looked up by token id, so its width
  does not change compute: speed matches oQ3.5h-hc8.
- Every other tensor is the same bytes as oQ3.5h-hc8: 2,995 non-table tensors were compared by SHA-256, none differ.
- The KL, task, speed and memory numbers here, and the method, are in
  [`ple-precision.md`](https://github.com/tc3oliver/llm-inference-systems/blob/research/qwen4-mac/research-threads/qwen4-compression/ple-precision.md) and its `data/` folder.
