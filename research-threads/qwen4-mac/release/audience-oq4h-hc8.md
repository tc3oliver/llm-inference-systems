**oQ4e's size, closer to BF16, with vision, tool calling and MTP kept.** A Hadamard-rotated 4-bit oQ build of
Qwen4-35B-A3B for [oMLX](https://github.com/jundot/omlx) on Apple Silicon.

- **8% lower KL against BF16 than oQ4e** (0.0282 vs 0.0308), and 23% lower on tool-call JSON (0.0120 vs 0.0155).
- **Fits a 48 GB Mac.** With SSD N-gram Offload the server peaked at 23.1 GB on a 32K prompt, and every 32K request
  completed under a 32 GB memory cap (a 48 GB Mac, emulated on a 64 GB one).
- **Up to 1.4x faster decode with MTP.** 142 tok/s on code at a 1K prompt with `mtp_fixed_depth: 2`, against 101
  with MTP off.
- **Vision and tools hold up.** 44 of 60 on a synthetic vision test (oQ4e: 45), tool calling 0.950 (oQ4e: 0.955).

### Which checkpoint should I use?

| Your Mac | Best fit | Why |
|---|---|---|
| 32 GB | [tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp) | the smaller sibling, 19.0 GB in memory with offload |
| 48-64 GB, fidelity first | **this one** | lowest KL against BF16 of the three |
| 48-64 GB, speed first | [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | fastest decode of the three |

**The trade-off:** decode is 12% to 14% slower than oQ4e at matched settings (101 vs 118 tok/s at a 1K prompt; 134
vs 153 with MTP at depth 1), and prefill is the same. A fix is proposed upstream in
[jundot/omlx#5998](https://github.com/jundot/omlx/pull/5998); its development builds decoded this checkpoint 8% to
10% faster.
