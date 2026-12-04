A smaller alternative to `Qwen4-35B-A3B-oQ4e-mtp` for Macs where memory is the constraint. It trades some
fidelity to BF16 for 3.4 GB less resident weight:

- **32 GB Mac, SSD N-gram Offload on.** 19.0 GB of weights stay resident (oQ4e: 22.4 GB), and the sampled server
  RSS at a 32K-token prompt was 20.5 GB (median of three; highest 20.8 GB), under the release rule's 24 GB budget (75% of 32 GB). macOS's
  default GPU memory limit on a 32 GB Mac may be lower than that; it was not checked, and the model was not run on a
  32 GB Mac.
- **48 GB Mac, table resident.** 75% of 48 GB is 36 GB. This checkpoint's 31.8 GB of weights leave about 4 GB for
  KV cache and buffers; oQ4e's 35.2 GB leave under 1 GB, so on 48 GB oQ4e would in practice need offload as well
  (Derived from file sizes; not run on a 48 GB Mac). With the table resident, decode on the test machine was 98 to
  109 tok/s against 94 to 105 with offload on (Speed below).
- **64 GB Mac or larger.** Both fit comfortably. If memory is not tight, oQ4e is closer to BF16 (mean KL 0.031 vs
  0.063, top-1 agreement 87.9% vs 82.7%).
  [tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp](https://huggingface.co/tc3oliver/Qwen4-35B-A3B-oQ4h-hc8-mtp) is oQ4e's
  size with mean KL 0.028, but decodes 12% to 14% slower than oQ4e.

Task scores are close to oQ4e's: tool calling 0.920 vs 0.955, HumanEval+ 0.890 vs 0.921, GSM8K 0.980 vs 0.970.
Each is inside oQ4e's 95% interval at n = 200, 164 and 200, so this sample cannot tell the two apart on these tasks.
In absolute terms the KL gap is largest on wikitext and prose and smallest on tool-call JSON and code; the
per-category rows are in the linked repository. Whether it compounds over long agent sessions is not established.

Prefill speed matches oQ4e's; decode is 1% to 5% slower at matched settings (Speed against oQ4e below).
