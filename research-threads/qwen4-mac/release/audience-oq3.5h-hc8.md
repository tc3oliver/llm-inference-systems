**Qwen4-35B-A3B on a 32 GB Mac.** A Hadamard-rotated 3.5-bit build for [oMLX](https://github.com/jundot/omlx) on
Apple Silicon, with vision, tool calling and fast MTP decoding included.

- **Runs on a 32 GB Mac (emulated).** With SSD N-gram Offload, 32K-token prompts decoded at 94 to 95 tok/s under a
  21 GB memory cap; 5 of 6 runs completed.
- **19.0 GB of weights in memory**, 3.4 GB less than oQ4e with the same offload, which costs 4% to 5% of decode
  speed (105 vs 109 tok/s at a 1K prompt).
- **Scores level with oQ4e.** Tool calling 0.920, GSM8K 0.980, HumanEval+ 0.890, each inside oQ4e's 95% interval;
  45 of 60 on a synthetic vision test, the same as oQ4e.
- **Faster with MTP on.** The recommended setting beat MTP off on every prompt tested (1.08x to 1.23x).

### Which checkpoint should I use?

| Your Mac | Best fit | Why |
|---|---|---|
| **32 GB** | **this one** | [oQ4h-hc8](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) does not load under a 32 GB Mac's cap |
| 48 GB | **this one** or [oQ4h-hc8](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp), offload on | both completed every 32K request under a 32 GB cap |
| 64 GB, fidelity first | [tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) | oQ4e's size, lowest KL against BF16 of the three |
| 64 GB, speed first | [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | fastest decode of the three |

**The trade-off:** this checkpoint drifts further from the original model than oQ4e (mean KL 0.063 vs 0.031), most on
wikitext and prose, least on code and tool-call JSON. Decode is 1% to 5% slower than oQ4e; prefill is the same.
