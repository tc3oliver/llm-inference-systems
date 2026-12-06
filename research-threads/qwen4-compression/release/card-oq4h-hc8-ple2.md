---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: mlx
pipeline_tag: image-text-to-text
tags:
  - mlx
  - omlx
  - oq
  - quantized
  - qwen4_moe
  - mtp
  - oqh
  - hadamard
---

# Qwen4-35B-A3B-oQ4h-hc8-ple2-mtp

**oQ4h-hc8 with 5.1 GB less on disk.** The n-gram table, 36% of oQ4h-hc8's weights, is stored at 2 bits instead of 4.
Everything else is byte-for-byte the same as [oQ4h-hc8](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp):
a Hadamard-rotated 4-bit build of Qwen4-35B-A3B for [oMLX](https://github.com/jundot/omlx) on Apple Silicon, with
vision, tool calling and fast MTP decoding.

- **30.1 GB instead of 35.2 GB**, and 1.8 GB smaller than oQ3.5h-hc8 with less drift from BF16 (mean KL 0.042
  vs 0.063).
- **Same speed as oQ4h-hc8.** Time to first token and decode speed match it at 1K, 8K and 32K prompts, with MTP off
  and on.
- **About 4.6 GB less server memory** with the table resident (sampled process memory, a lower bound: 27.7 to 27.9 GB against 32.3 to 32.6 GB).
- **Tasks hold up.** Tool calling 0.950, GSM8K 0.985, HumanEval+ 0.890, and all 100 tool-call turns correct in
  a 57K-token conversation.

**The trade-off:** the 2-bit table drifts more than oQ4h-hc8 (mean KL 0.042 vs 0.028), and most on tool-call JSON
(0.027 vs 0.012; worst-case p99 0.49 vs 0.14). Task scores did not show it.

### Which checkpoint should I use?

| Your Mac | Best fit | Why |
|---|---|---|
| 32 GB | [oQ3.5h-hc8-ple2](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-ple2-mtp) | 3 of 3 32K requests completed under a 21 GB cap with offload on; this one does not load under a 32 GB Mac's cap |
| 48 GB | **this one**, offload on | 3 of 3 32K requests completed under a 32 GB cap at 20 s to first token |
| 64 GB, fidelity first | [oQ4h-hc8](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) | lowest drift from BF16 |
| 64 GB, smaller download | **this one** | 5.1 GB less than oQ4h-hc8 at the same speed |

## Quick start

Tested on oMLX commits 46a31ded.

```bash
hf download tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-ple2-mtp --local-dir ~/.omlx/models/Qwen4-35B-A3B-oQ4h-hc8-ple2-mtp
omlx serve   # serves ~/.omlx/models on port 8000 by default
```

Then set the model's settings, in the admin dashboard or over the admin API
(add `-H "Authorization: Bearer <key>"` if the server has an API key):

```bash
curl -X PUT http://127.0.0.1:8000/admin/api/models/Qwen4-35B-A3B-oQ4h-hc8-ple2-mtp/settings \
  -H "Content-Type: application/json" \
  -d '{"trust_remote_code": true, "qwen4_ple_ssd_offload": false, "mtp_enabled": true, "mtp_fixed_depth": 1}'
```

- `trust_remote_code`: required; the tokenizer and chat template are Python files from the base Qwen model, shipped
  in this repository.
- `qwen4_ple_ssd_offload` (SSD N-gram Offload): reads the n-gram embedding table from SSD instead of keeping it in
  memory. False suits a 64 GB Mac; on a smaller Mac set it to true (Smaller Macs below has the numbers).
- `mtp_enabled` with `mtp_fixed_depth: 1`: the built-in MTP head drafts tokens ahead. Faster than MTP off in every case tested (MTP speed below).

OpenAI-compatible API. Qwen4 thinks by default; every number on this card uses thinking off:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen4-35B-A3B-oQ4h-hc8-ple2-mtp",
  "messages": [{"role": "user", "content": "Write a Python function that reverses a linked list."}],
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

## Quality

How far the quantized weights drift from the BF16 reference (`Qwen4-35B-A3B-BF16`), next to `Qwen4-35B-A3B-oQ4h-hc8-mtp`. KL is
measured on the BF16 model's top-k tokens over a generated corpus (a lower bound); task scores are sampled subsets,
not leaderboard runs, with 95% intervals at the stated n.

| metric | Qwen4-35B-A3B-oQ4h-hc8-ple2-mtp | Qwen4-35B-A3B-oQ4h-hc8-mtp | Qwen4-35B-A3B-BF16 |
|---|---|---|---|
| mean KL vs BF16 | 0.04225 | 0.02820 | reference |
| p99 KL vs BF16 | 0.5827 | 0.3693 | reference |
| top-1 agreement with BF16 | 0.8624 | 0.8749 | reference |
| perplexity | 6.951 | 6.927 | 6.923 |
| GSM8K | 0.985 [0.957, 0.995] n=200 | 0.970 [0.936, 0.986] n=200 | – |
| HumanEval+ | 0.890 [0.833, 0.929] n=164 | 0.915 [0.862, 0.948] n=164 | – |
| tool calling | 0.950 [0.910, 0.973] n=200 | 0.950 [0.910, 0.973] n=200 | – |

Qwen4-35B-A3B-BF16 is too large to run the tasks on the test machine.

## Speed and memory

Measured on Apple M4 Max, 64 GB, one request at a time. The offload column is `qwen4_ple_ssd_offload`.

256 output tokens per request.

| offload | prompt tokens | runs | first token, s | decode tok/s |
|---|---|---|---|---|
| off | 1133 | 3 | 0.70 | 99.5 |
| off | 8475 | 3 | 5.00 | 93.6 |
| off | 33460 | 3 | 20.10 | 89.8 |

Peak process memory during the cold requests in Speed: offload off: 27.8 GB.

| Loading mode | Weight files loaded | `Qwen4-35B-A3B-oQ4h-hc8-mtp` |
|---|---|---|
| N-gram table resident (default) | 30.1 GB / 28.0 GiB | 35.2 GB / 32.8 GiB |
| `qwen4_ple_ssd_offload` on | 22.4 GB / 20.8 GiB | 22.4 GB / 20.8 GiB |

Sizes of the weight files; context memory comes on top.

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

Same task, seed and settings for both (greedy, thinking off); intervals are 95% Wilson. The 4-bit-table rows are earlier runs of the same tasks, not matched in time. Long-context tool use scores each of four tool-call turns after a long filler context.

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
| 32 GB (21 GB cap) | refused to load; use [oQ3.5h-hc8-ple2](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-ple2-mtp), which completed 3 of 3 32K requests under this cap with offload on | refused to load |

On a 48 GB Mac, turn SSD N-gram Offload on.

## How it was made

Name key: **h** = Hadamard-rotated experts, **hc8** = hyper-connection projections kept at 8-bit, **ple2** = the n-gram (PLE) embedding table at 2 bits, **mtp** = multi-token prediction head included.

- [tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) with its n-gram table requantized from the
  BF16 source to 2-bit affine, group 32 (oMLX's table layout, one bit width lower). The table is looked up by token id, so its width
  does not change compute: speed matches oQ4h-hc8.
- Every other tensor is the same bytes as oQ4h-hc8: 2,875 non-table tensors were compared by SHA-256, none differ.
- The KL, task, speed and memory numbers here, and the method, are in
  [`ple-precision.md`](https://github.com/tc3oliver/llm-inference-systems/blob/research/qwen4-mac/research-threads/qwen4-compression/ple-precision.md) and its `data/` folder.

## Compatibility

| runtime | loads this model |
|---|---|
| oMLX (tested at 46a31ded) | Yes |
| mlx-lm | No (oQh codes are oMLX-only) |
| mlx-vlm | No (oQh codes are oMLX-only) |

## Limitations

- Timed on one Apple M4 Max, 64 GB, one request at a time, with short outputs (128 to 256 tokens).
- Smaller Macs were emulated on that machine with a memory cap of two thirds of RAM (an assumed budget; Apple
  does not publish it).
- Runtimes other than oMLX were not tried.

## Storage formats

oQ4h-hc8-ple2-mtp quantization of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (revision `849378c8db0d4537b7c6731738147378729d8920`), made with
the oMLX oQ quantizer (commit `46a31ded`), 30.1 GB on disk (Hadamard-rotated codes, oMLX only). It keeps the language model, the
n-gram embedding, the vision encoder and the multi-token prediction (MTP) head.

| Storage format | Logical weights | Share | Tensor storage | Effective bits/weight |
|---|---|---|---|---|
| Affine 4-bit, group 64 | 0.805B | 1.42% | 0.422 GiB | 4.50 |
| Affine 6-bit, group 64 | 0.509B | 0.89% | 0.385 GiB | 6.50 |
| Affine 8-bit, group 128 | 0.129B | 0.23% | 0.124 GiB | 8.25 |
| Affine 8-bit, group 64 | 2.218B | 3.90% | 2.195 GiB | 8.50 |
| BF16 | 0.470B | 0.83% | 0.875 GiB | 16.00 |
| oQh Hadamard 4-bit, block 256, group 128 | 24.428B | 42.99% | 12.086 GiB | 4.25 |
| oQh Hadamard 5-bit, block 256, group 128 | 7.785B | 13.70% | 4.758 GiB | 5.25 |
| N-gram affine 2-bit, group 32 | 20.480B | 36.04% | 7.153 GiB | 3.00 |
| **Total** | **56.823B** | **100%** | **27.997 GiB** | **4.232** |

## Provenance

- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), revision `849378c8db0d4537b7c6731738147378729d8920`, Apache-2.0.
- Quantizer: oMLX oQ at commit `46a31ded`.
- Measurement code and data: https://github.com/tc3oliver/llm-inference-systems
