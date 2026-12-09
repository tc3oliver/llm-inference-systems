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

## perseq-*.npz and bootstrap-*.json

`perseq-<model>.npz`: per-sequence mean KL, top-1 agreement and category for the 64 reference sequences (arrays `kl`, `top1`, `cats`), written by
`tools.quant_kl score --per-seq` (a new optional flag; without it the output is unchanged). Rescoring reproduced the `all` rows above to the printed
digits. `bootstrap-ours-vs-oQ4h-mtp.json` and `bootstrap-ours-vs-oQ4e-mtp.json`: `scripts/paired_bootstrap.py`, 10,000 draws, seed 0, resampling
sequences with the same indices for both arms; 95% percentile interval on (ours minus comparator).

Mean-KL difference (negative = ours closer to BF16), top-1 difference, 95% interval:

| category (n seq) | ours - oQ4h KL | top-1 | ours - oQ4e KL | top-1 |
|---|---|---|---|---|
| all (64) | -0.0005 [-0.0014, +0.0004] | +0.0007 [-0.0060, +0.0072] | -0.0020 [-0.0033, -0.0008] | +0.0050 [-0.0023, +0.0127] |
| code (16) | +0.0004 [-0.0001, +0.0011] | -0.0017 [-0.0048, +0.0016] | -0.0002 [-0.0008, +0.0005] | -0.0021 [-0.0061, +0.0022] |
| prose (16) | -0.0013 [-0.0031, +0.0006] | +0.0039 [-0.0215, +0.0289] | -0.0011 [-0.0031, +0.0009] | +0.0080 [-0.0198, +0.0362] |
| tool_json (16) | +0.0000 [-0.0007, +0.0007] | +0.0045 [+0.0006, +0.0082] | -0.0012 [-0.0021, -0.0005] | +0.0070 [+0.0002, +0.0141] |
| wikitext (16) | -0.0009 [-0.0039, +0.0019] | -0.0039 [-0.0094, +0.0015] | -0.0056 [-0.0097, -0.0012] | +0.0071 [-0.0005, +0.0142] |

Measured, on this one 64-sequence reference (sequences are the resampling unit; the per-category rows have 16 and are wide). Ours has lower KL
than oQ4e (the interval excludes zero overall, on tool_json and on wikitext); against oQ4h it is not distinguishable. Top-1 differences are inside
their intervals overall. Seven intervals are quoted per arm pair with no multiplicity correction, so the category-level exclusions are the weaker
claims. Not established: that this ordering holds on another reference text set or in task quality.
