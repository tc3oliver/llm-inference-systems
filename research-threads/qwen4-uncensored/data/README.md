# Qwen4 uncensored thread data

One machine (`platform: apple-m4max`, 64 GB). Nothing here is smoothed or back-filled; an unmeasured field is `null`.

## kl-*.jsonl

| file | rows | what |
|---|---|---|
| `kl-Qwen4-35B-A3B-Uncensored-oQ4h-hc8-mtp-srcmtp.jsonl` | 5 | our locally built oQ4h-hc8 arm (source MTP weights), scored by `tools/quant_kl score` against the BF16 reference below |
| `kl-Qwen4-35B-A3B-Uncensored-oQ4e-mtp.jsonl` | 5 | comparator `dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp`, revision `2c74665d3081bfaff5ffab148e6cc79c4fde6376` |
| `kl-Qwen4-35B-A3B-Uncensored-oQ4h-mtp.jsonl` | 5 | comparator `zviratko/Qwen4-35B-A3B-Uncensored-oQ4h-mtp`, revision `9db9ee077e472f95bed56e1a85ca562605976e9c` |

Reference: `OpenUncensored/Qwen4-35B-A3B-Uncensored` revision `0b86787a3396095bc19ab2746ac58040ee53cc01`, streamed one decoder layer at a time
(`tools.quant_kl reference --n-seq 64 --seq-len 512 --k 64 --seed 0`, wikitext-2 test split, 180 s, peak 5.9 GB). All three files read the same
reference cache, so positions are identical across arms. Cache holds token ids and numbers only. oMLX build `9722db09` (the same release that ran
the dry runs).

Each file has one row per category (code, prose, tool_json, wikitext; 8,176 positions each) plus `all` (32,704). KL is over the reference top-64 plus
a tail bucket, so it is a lower bound on full-vocabulary KL. The `prose` category is generated word sequences, so its top-1 agreement says little.

`all` rows, mean KL / p99 KL / top-1 agreement:

| arm | KL | p99 | top-1 |
|---|---|---|---|
| ours (oQ4h-hc8, source MTP) | 0.0258 | 0.329 | 0.8915 |
| oQ4h (zviratko) | 0.0263 | 0.338 | 0.8908 |
| oQ4e (dsif2012) | 0.0279 | 0.336 | 0.8866 |

Measured, one run per arm, no interval computed. The gaps are small (about 0.0005 to 0.002 KL, 0.1 to 0.5 point top-1) and one 64-sequence
reference does not show they exceed the sampling noise; no ranking claim follows from this table alone.
