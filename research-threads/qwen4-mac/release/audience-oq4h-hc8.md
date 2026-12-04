An alternative to `Qwen4-35B-A3B-oQ4e-mtp` at the same size (4.953 vs 4.958 bits/weight, Derived from the tensor
files) that trades decode speed for fidelity. **It decodes 12% to 14% slower than oQ4e** at matched settings (Speed
against oQ4e below), with the same prefill speed. In return it sits closer to BF16 on most of the KL corpus:

- Mean KL vs BF16 0.0282 against oQ4e's 0.0308 (8% lower), with tool-call JSON 0.0120 against 0.0155 (23% lower),
  prose and wikitext also lower. **Code is slightly higher** (0.0073 against 0.0070), and top-1 agreement is 0.875
  against 0.878. So it is not closer to BF16 everywhere.
- Task scores match oQ4e's within noise: tool calling 0.950 vs 0.955, GSM8K 0.970 vs 0.970, HumanEval+ 0.915 vs
  0.921, each inside oQ4e's 95% interval (n = 200, 200, 164).

Memory needs are oQ4e's, from file sizes (Derived; the test machine is 64 GB, 48 and 32 GB Macs were not run):

- **64 GB Mac**: the table can stay resident (35.2 GB of weights).
- **48 GB Mac**: use SSD N-gram Offload; 22.4 GB of weights stay resident, well under the 36 GB that 75% of 48 GB allows.
- **32 GB Mac**: 22.4 GB of weights leaves little of a 24 GB budget for KV cache. Use
  [tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ3.5h-hc8-mtp)
  (19.0 GB resident) instead.

Pick it over oQ4e when output fidelity, tool-call JSON especially, matters more than decode speed; otherwise oQ4e
is the faster choice at the same memory.
