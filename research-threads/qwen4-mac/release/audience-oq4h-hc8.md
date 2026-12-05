**Same size as oQ4e, with less drift from the original model on average.** A Hadamard-rotated 4-bit build of Qwen4-35B-A3B for
[oMLX](https://github.com/jundot/omlx) on Apple Silicon, with vision, tool calling and fast MTP decoding included.

- **Less drift from BF16:** mean KL 8% lower than oQ4e (0.0282 vs 0.0308), 23% lower on tool-call JSON; slightly
  higher on code (0.0073 vs 0.0070).
- **Fits a 48 GB Mac (emulated).** With SSD N-gram Offload: 23.1 GB peak on a 32K-token prompt, and every 32K
  request completed under a 32 GB memory cap. In matched runs, offload cost 6% to 8% of decode speed with MTP off and
  2.5% to 3.4% with MTP on, the recommended setting.
- **1.3x faster on code with MTP on.** 132 tok/s with the recommended setting, against 101 with MTP off.
- **Vision and tools hold up.** 44 of 60 on a synthetic vision test (oQ4e: 45), tool calling 0.950 (oQ4e: 0.955).

### Which checkpoint should I use?

| Your Mac | Best fit | Why |
|---|---|---|
| 32 GB | [tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp) | this one does not load under a 32 GB Mac's cap |
| 48 GB | **this one** or [oQ3.5h-hc8](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp), offload on | both completed every 32K request under a 32 GB cap |
| 64 GB, fidelity first | **this one** | lowest KL against BF16 of the three |
| 64 GB, speed first | [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | fastest decode of the three |

**The trade-off:** decode is 12% to 14% slower than oQ4e (101 vs 118 tok/s at a 1K prompt); prefill is the same.
