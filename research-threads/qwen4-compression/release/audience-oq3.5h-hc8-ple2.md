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
