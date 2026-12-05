**Qwen4-35B-A3B for 32 GB Macs.** A Hadamard-rotated 3.5-bit oQ build for [oMLX](https://github.com/jundot/omlx)
on Apple Silicon, with vision, tool calling and the MTP head kept.

- **Runs under a 21 GB memory cap.** With SSD N-gram Offload on a 32 GB Mac (emulated with a 21 GB cap on a 64 GB
  one), 5 of 6 requests with a 32K-token prompt completed, decoding at 94 to 95 tok/s.
- **19.0 GB of weights in memory**, 3.4 GB less than `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` with the same offload.
  Offload costs 4% to 5% of decode speed (105 vs 109 tok/s at a 1K prompt).
- **Scores level with oQ4e.** Tool calling 0.920, GSM8K 0.980, HumanEval+ 0.890, each inside oQ4e's 95% interval;
  45 of 60 on a synthetic vision test, the same as oQ4e.
- **Faster with MTP.** `mtp_fixed_depth: 1` beat MTP off on every prompt tested (1.08x to 1.23x); depth 2 reached
  1.36x on short code.

### Which checkpoint should I use?

| Your Mac | Best fit | Why |
|---|---|---|
| **32 GB** | **this one** | [oQ4h-hc8](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) does not load under the same 21 GB cap |
| 48 GB | this one or [oQ4h-hc8](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp), offload on | both completed every 32K request under a 32 GB cap |
| 64 GB, fidelity first | [tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) | oQ4e's size, 8% lower mean KL vs BF16 than oQ4e |
| 64 GB, speed first | [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | fastest decode of the three |

**The trade-off:** mean KL vs BF16 is 0.063 against oQ4e's 0.031, so this checkpoint drifts further from the original
model, most on wikitext and prose, least on code and tool-call JSON. Decode is 1% to 5% slower than oQ4e at matched
settings; prefill is the same.
