**Qwen4-35B-A3B in 19 GB of resident weights, sized for 32 GB Macs.** A Hadamard-rotated 3.5-bit oQ quantization for
[oMLX](https://github.com/jundot/omlx) on Apple Silicon, with vision, tool calling and the MTP head kept.

- **3.4 GB smaller than oQ4e where it counts.** With SSD N-gram Offload, 19.0 GB of weights stay in memory against
  22.4 GB for `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`. A 32K-token prompt sampled 20.5 GB of server memory, inside
  the 24 GB that 75% of a 32 GB Mac allows.
- **Task scores within noise of oQ4e.** Tool calling 0.920, GSM8K 0.980, HumanEval+ 0.890, each inside oQ4e's 95%
  interval.
- **About 109 tok/s decode on an M4 Max, more with MTP.** `mtp_fixed_depth: 1` was faster than MTP off on every
  prompt tested (1.08x to 1.23x); depth 2 reached 1.36x on short code.
- **Measured, not guessed.** Every number on this card comes from a run recorded in the
  [linked repository](https://github.com/tc3oliver/llm-inference-systems), with its method.

### Which checkpoint should I use?

| Your Mac | Best fit | Why |
|---|---|---|
| **32 GB** | **this one** | 19.0 GB resident with offload; oQ4e's 22.4 GB leaves little room for context |
| 48 GB | this one, table resident | 31.8 GB of weights fit the 36 GB budget without offload; oQ4e and oQ4h-hc8 (35.2 GB) need offload on |
| 64 GB, fidelity first | [tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) | oQ4e's size, 8% lower mean KL vs BF16 |
| 64 GB, speed first | [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | fastest decode of the three |

**The trade-off, up front.** Mean KL vs BF16 is 0.063 against oQ4e's 0.031: this checkpoint drifts further from the
original model's token distribution, most on wikitext and prose, least on code and tool-call JSON. Decode is 1% to 5%
slower than oQ4e at matched settings; prefill is the same. Only the 64 GB tier was run: the 32 and 48 GB rows come
from file sizes and memory sampled on a 64 GB machine (Memory tiers below).
