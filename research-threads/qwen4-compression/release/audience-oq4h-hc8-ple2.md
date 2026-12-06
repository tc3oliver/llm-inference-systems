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
