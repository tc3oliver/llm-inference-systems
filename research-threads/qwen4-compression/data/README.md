# Qwen4 compression thread data

Nothing here is smoothed or back-filled. An unmeasured field is `null`.

## raw/

| file | rows | what |
|---|---|---|
| `expert-stats/oq4e-seed0.jsonl` | 160 | `tools/optkit/expert_stats.py` on mlx-community/Qwen4-35B-A3B-oQ4e-mtp, research oMLX build, one 64 GB machine, 2026-12-05: 33 seeded sequences of 2,048 tokens (67,584 tokens; code and prose from `workloads/generator.py`, multilingual from a seeded six-language word list in the tool; synthetic, no text stored). One row per category (`all`, `code`, `prose`, `multilingual`; 22,528 tokens each except `all`) and layer (40). Router is 256 experts, top-8, `norm_topk_prob` false, so weights are softmax probabilities over all 256. Fields: per-expert selection `count` and weight `mass`; `cover_count` / `cover_mass` (fewest experts reaching 50/90/99% of selections or of weight mass); `dead` (never selected); `tail_*` (the 8th pick's weight, and its share of that token's top-8 weight). Single sequence length, single seed; one forward per sequence with no KV cache. Evidence: Observed. |
| `expert-stats/oq4e-seed0.coactivation.npz` | 1 array, [40,256,256] int32 | Same run, `all` category: co-selection counts per layer (diagonal = selection count). |

The calibration text is word salad from small vocabularies, not natural text, so dead-expert counts
and coverage describe this mix and say less about real traffic.
