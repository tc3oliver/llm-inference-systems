# Qwen4 compression thread data

Nothing here is smoothed or back-filled. An unmeasured field is `null`.

## raw/

| file | rows | what |
|---|---|---|
| `expert-stats/oq4e-seed0.jsonl` | 160 | `tools/optkit/expert_stats.py` on mlx-community/Qwen4-35B-A3B-oQ4e-mtp, research oMLX build, one 64 GB machine, 2026-12-05: 33 seeded sequences of 2,048 tokens (67,584 tokens; code and prose from `workloads/generator.py`, multilingual from a seeded six-language word list in the tool; synthetic, no text stored). One row per category (`all`, `code`, `prose`, `multilingual`; 22,528 tokens each except `all`) and layer (40). Router is 256 experts, top-8, `norm_topk_prob` false, so weights are softmax probabilities over all 256. Fields: per-expert selection `count` and weight `mass`; `cover_count` / `cover_mass` (fewest experts reaching 50/90/99% of selections or of weight mass); `dead` (never selected); `tail_*` (the 8th pick's weight, and its share of that token's top-8 weight). Single sequence length, single seed; one forward per sequence with no KV cache. Evidence: Observed. |
| `expert-stats/oq4e-seed0.coactivation.npz` | 1 array, [40,256,256] int32 | Same run, `all` category: co-selection counts per layer (diagonal = selection count). |
| `expert-stats/oq4e-natural-seed0.jsonl` | 120 | Same tool and checkpoint with `--corpus natural` (2026-12-05): this repository's own Python source (16 sequences of 2,048 tokens) plus the public wikitext-2 test slice streamed at run time (16 sequences of 1,037 to 1,558 tokens; the slice is short), 53,342 tokens; rows per category (`all`, `source`, `wikitext`) and layer (40). Text is read at run time and not stored. Checks the synthetic mix: dead experts summed over layers 296 synthetic vs 46 natural (25 dead in both); median experts for 90% of mass 78.5 vs 126.5. Evidence: Observed. |

The synthetic calibration text is word salad from small vocabularies. `oq4e-natural-seed0.jsonl` shows its
dead-expert counts and its concentration overstate those of natural text: do not read the synthetic dead experts as prunable.

## quality/

| file | rows | what |
|---|---|---|
| `kl-oq4h-hc8-ple3.jsonl`, `kl-oq4h-hc8-ple2.jsonl` | 5 each | `tools/quant_kl score` against the BF16 reference cache used for `qwen4-mac/data/quality/` (same 32,704 positions, top-64 plus tail, so a lower bound on full-vocabulary KL); one row per category plus `all`. Arms are the published oQ4h-hc8 with only the n-gram table requantized from the BF16 source to 3 and 2 bits (group 32, affine), every other tensor copied raw (`../ple-precision.md`). A 4-bit requantization of one source shard reproduced the published table bytes exactly. Evidence: Measured (one run each, no repeat, no interval). |
