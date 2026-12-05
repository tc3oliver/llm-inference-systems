**oQ4e's size, 8% lower KL against BF16, and 23% lower on tool-call JSON.** A Hadamard-rotated 4-bit oQ quantization
of Qwen4-35B-A3B for [oMLX](https://github.com/jundot/omlx) on Apple Silicon, with vision, tool calling and the MTP
head kept.

- **Same memory as oQ4e.** 4.953 bits/weight against 4.958; 22.4 GB stays resident with SSD N-gram Offload, 35.2 GB
  with the table in memory.
- **Lower KL against BF16 than oQ4e on three of four text types.** Mean KL 0.0282 vs 0.0308; tool-call JSON 0.0120
  vs 0.0155; prose and wikitext lower too. Code is the exception (0.0073 vs 0.0070).
- **Task scores level with oQ4e.** Tool calling 0.950, GSM8K 0.970, HumanEval+ 0.915, each inside oQ4e's 95%
  interval.
- **Measured, not guessed.** Every number on this card comes from a run recorded in the
  [linked repository](https://github.com/tc3oliver/llm-inference-systems), with its method.

### Which checkpoint should I use?

| Your Mac | Best fit | Why |
|---|---|---|
| 32 GB | [tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp) | 19.0 GB resident with offload |
| 48-64 GB, fidelity first, tool calling especially | **this one** | lowest KL against BF16 of the three |
| 48-64 GB, speed first | [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | fastest decode of the three |

**The trade-off, up front.** It decodes 12% to 14% slower than oQ4e at matched settings (101 vs 118 tok/s at a 1K
prompt on an M4 Max); prefill is the same. Most of that gap is the serving path: per the oMLX source, it fuses oQ4e's
routed-expert block into two launches and skips fusing this checkpoint's, and disabling that fusion on oQ4e recovers
83% to 93% of the gap (matched control in the linked repository). Turn on MTP: `mtp_fixed_depth: 1` decoded 13%
to 33% faster than MTP off on this checkpoint, but oQ4e gains from MTP too, and with both at depth 1 this checkpoint
still decoded 9% to 14% slower (134 vs 153 tok/s on code at 1K). Pick it when the fidelity matters more than the
decode speed.
