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

# Qwen4-35B-A3B-oQ3.5h-hc8-ple2-mtp

**oQ3.5h-hc8 with 5.1 GB less on disk.** The n-gram table is stored at 2 bits instead of 4; everything else is
byte-for-byte the same as [oQ3.5h-hc8](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp): a
Hadamard-rotated 3.5-bit build of Qwen4-35B-A3B for [oMLX](https://github.com/jundot/omlx) on Apple Silicon, with
vision, tool calling and fast MTP decoding.

- **26.7 GB instead of 31.8 GB.**
- **Same speed as oQ3.5h-hc8.** Time to first token and decode speed match it at 1K, 8K and 32K prompts, with MTP
  off and on.
- **Runs under a 21 GB memory cap (emulated 32 GB Mac).** With SSD N-gram Offload on, 3 of 3 32K-token requests completed at 94.8 tok/s, with 48 to 80 s to first token under that cap.
- **Tasks hold up.** Tool calling 0.920, GSM8K 0.970, HumanEval+ 0.896, and 0.990 on tool use in a 57K-token
  conversation (100 turns).

**The trade-off:** more drift from BF16 than oQ3.5h-hc8 (mean KL 0.071 vs 0.063), most on tool-call
JSON (0.032 vs 0.023; p99 0.46 vs 0.29). Task scores did not show it.

### Which checkpoint should I use?

| Your Mac | Best fit | Why |
|---|---|---|
| 32 GB | **this one**, offload on | 3 of 3 32K requests completed under a 21 GB cap |
| 48 GB | [oQ4h-hc8-ple2](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-ple2-mtp) or [oQ4h-hc8](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp), offload on | closer to BF16 than this one |
| 64 GB | [oQ4h-hc8](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) | lowest drift from BF16 |

## Quick start

Tested on oMLX commits 46a31ded.

```bash
hf download tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-ple2-mtp --local-dir ~/.omlx/models/Qwen4-35B-A3B-oQ3.5h-hc8-ple2-mtp
omlx serve   # serves ~/.omlx/models on port 8000 by default
```

Then set the model's settings, in the admin dashboard or over the admin API
(add `-H "Authorization: Bearer <key>"` if the server has an API key):

```bash
curl -X PUT http://127.0.0.1:8000/admin/api/models/Qwen4-35B-A3B-oQ3.5h-hc8-ple2-mtp/settings \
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
  "model": "Qwen4-35B-A3B-oQ3.5h-hc8-ple2-mtp",
  "messages": [{"role": "user", "content": "Write a Python function that reverses a linked list."}],
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

## Quality

How far the quantized weights drift from the BF16 reference (`Qwen4-35B-A3B-BF16`), next to `Qwen4-35B-A3B-oQ3.5h-hc8-mtp`. KL is
measured on the BF16 model's top-k tokens over a generated corpus (a lower bound); task scores are sampled subsets,
not leaderboard runs, with 95% intervals at the stated n.

| metric | Qwen4-35B-A3B-oQ3.5h-hc8-ple2-mtp | Qwen4-35B-A3B-oQ3.5h-hc8-mtp | Qwen4-35B-A3B-BF16 |
|---|---|---|---|
| mean KL vs BF16 | 0.07121 | 0.06303 | reference |
| p99 KL vs BF16 | 0.9830 | 0.7798 | reference |
| top-1 agreement with BF16 | 0.8220 | 0.8268 | reference |
| perplexity | 7.001 | 6.964 | 6.923 |
| GSM8K | 0.970 [0.936, 0.986] n=200 | 0.980 [0.950, 0.992] n=200 | – |
| HumanEval+ | 0.896 [0.840, 0.934] n=164 | 0.890 [0.833, 0.929] n=164 | – |
| tool calling | 0.920 [0.874, 0.950] n=200 | 0.920 [0.874, 0.950] n=200 | – |

Qwen4-35B-A3B-BF16 is too large to run the tasks on the test machine.

## Speed and memory

Measured on Apple M4 Max, 64 GB, one request at a time. The offload column is `qwen4_ple_ssd_offload`.

256 output tokens per request.

| offload | prompt tokens | runs | first token, s | decode tok/s |
|---|---|---|---|---|
| off | 1133 | 3 | 0.71 | 106.4 |
| off | 8475 | 3 | 4.98 | 101.5 |
| off | 33460 | 3 | 20.01 | 98.7 |

Peak process memory during the cold requests in Speed: offload off: 25.5 GB.

| Loading mode | Weight files loaded | `Qwen4-35B-A3B-oQ3.5h-hc8-mtp` |
|---|---|---|
| N-gram table resident (default) | 26.7 GB / 24.9 GiB | 31.8 GB / 29.6 GiB |
| `qwen4_ple_ssd_offload` on | 19.0 GB / 17.7 GiB | 19.0 GB / 17.7 GiB |

Sizes of the weight files; context memory comes on top.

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

Same task, seed and settings for both (greedy, thinking off); intervals are 95% Wilson. The 4-bit-table rows are earlier runs of the same tasks, not matched in time. Long-context tool use scores each of four tool-call turns after a long filler context.

| task | this | 4-bit table | n |
|---|---|---|---|
| tool calling | 0.920 [0.874, 0.950] | 0.920 [0.874, 0.950] | 200 |
| GSM8K | 0.970 [0.936, 0.986] | 0.980 [0.950, 0.992] | 200 |
| HumanEval+ | 0.896 [0.840, 0.934] | 0.890 [0.833, 0.929] | 164 |
| long-context tool use (56,887 to 57,172 tokens, 4 turns) | 0.990 | 1.000 | 100 |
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

Under the 21 GB cap the machine is short of memory and the first token is slow; oQ3.5h-hc8 under the same cap (earlier session) took 49 to 60 s
and completed 2 of 3 with offload on.

## How it was made

Name key: **h** = Hadamard-rotated experts, **hc8** = hyper-connection projections kept at 8-bit, **ple2** = the n-gram (PLE) embedding table at 2 bits, **mtp** = multi-token prediction head included.

- [tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp) with its n-gram table requantized from the
  BF16 source to 2-bit affine, group 32 (oMLX's table layout, one bit width lower). The table is looked up by token id, so its width
  does not change compute: speed matches oQ3.5h-hc8.
- Every other tensor is the same bytes as oQ3.5h-hc8: 2,995 non-table tensors were compared by SHA-256, none differ.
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

oQ3.5h-hc8-ple2-mtp quantization of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (revision `849378c8db0d4537b7c6731738147378729d8920`), made with
the oMLX oQ quantizer (commit `46a31ded`), 26.7 GB on disk (Hadamard-rotated codes, oMLX only). It keeps the language model, the
n-gram embedding, the vision encoder and the multi-token prediction (MTP) head.

| Storage format | Logical weights | Share | Tensor storage | Effective bits/weight |
|---|---|---|---|---|
| Affine 3-bit, group 64 | 0.705B | 1.24% | 0.287 GiB | 3.50 |
| Affine 4-bit, group 64 | 0.842B | 1.48% | 0.441 GiB | 4.50 |
| Affine 5-bit, group 128 | 0.608B | 1.07% | 0.372 GiB | 5.25 |
| Affine 6-bit, group 128 | 0.004B | 0.01% | 0.003 GiB | 6.25 |
| Affine 6-bit, group 64 | 0.509B | 0.89% | 0.385 GiB | 6.50 |
| Affine 8-bit, group 128 | 0.129B | 0.23% | 0.124 GiB | 8.25 |
| Affine 8-bit, group 64 | 0.864B | 1.52% | 0.855 GiB | 8.50 |
| BF16 | 0.470B | 0.83% | 0.875 GiB | 16.00 |
| oQh Hadamard 3-bit, block 256, per-row scale | 5.906B | 10.39% | 2.068 GiB | 3.01 |
| oQh Hadamard 4-bit, block 256, per-row scale | 26.307B | 46.30% | 12.303 GiB | 4.02 |
| N-gram affine 2-bit, group 32 | 20.480B | 36.04% | 7.153 GiB | 3.00 |
| **Total** | **56.823B** | **100%** | **24.866 GiB** | **3.759** |

## Provenance

- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), revision `849378c8db0d4537b7c6731738147378729d8920`, Apache-2.0.
- Quantizer: oMLX oQ at commit `46a31ded`.
- Measurement code and data: https://github.com/tc3oliver/llm-inference-systems
