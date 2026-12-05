# Qwen4 compression thread data

Nothing here is smoothed or back-filled. An unmeasured field is `null`.

## raw/

| file | rows | what |
|---|---|---|
| `expert-stats/oq4e-seed0.jsonl` | 160 | `tools/optkit/expert_stats.py` on mlx-community/Qwen4-35B-A3B-oQ4e-mtp, research oMLX build, one 64 GB machine, 2026-12-05: 33 seeded sequences of 2,048 tokens (67,584 tokens; code and prose from `workloads/generator.py`, multilingual from a seeded six-language word list in the tool; synthetic, no text stored). One row per category (`all`, `code`, `prose`, `multilingual`; 22,528 tokens each except `all`) and layer (40). Router is 256 experts, top-8, `norm_topk_prob` true (read from the loaded block; `config.json` omits it and the config class defaults it to true), so the weights are the top-8 softmax probabilities renormalized to sum to 1. A first version of this file assumed false and recorded raw softmax mass; it was rerun with the same seed and replaced (counts, dead experts and `tail_share` were unchanged). Fields: per-expert selection `count` and weight `mass`; `cover_count` / `cover_mass` (fewest experts reaching 50/90/99% of selections or of weight mass); `dead` (never selected); `tail_*` (the 8th pick's weight, and its share of that token's top-8 weight). Single sequence length, single seed; one forward per sequence with no KV cache. Evidence: Observed. |
| `expert-stats/oq4e-seed0.coactivation.npz` | 1 array, [40,256,256] int32 | Same run, `all` category: co-selection counts per layer (diagonal = selection count). |
| `expert-stats/oq4e-natural-seed0.jsonl` | 120 | Same tool and checkpoint with `--corpus natural` (2026-12-05): this repository's own Python source at run time (16 sequences of 2,048 tokens; the file set changes with the repository, so a rerun later gives different text) plus the public wikitext-2 test slice streamed at run time (16 sequences of 1,037 to 1,558 tokens; the slice is short), 53,342 tokens; rows per category (`all`, `source`, `wikitext`) and layer (40). Text is read at run time and not stored. Checks the synthetic mix: dead experts summed over layers 296 synthetic vs 52 natural; median experts for 90% of mass 78 vs 127. Evidence: Observed. |
| `topk-reduction/kl-<arm>.jsonl` | 5 each, 9 files | `../../topk-reduction.md`: `tools.quant_kl score` on the 32,704-position qwen4-mac corpus (same BF16 reference cache) for config-copy arms `-k8`, `-k7`, `-k6`, `-k5` of oQ4h-hc8 and oQ4e, and oQ3.5h-hc8 `-k8`. One row per category plus `all`. The oQ4h-hc8 `-k8` arm reproduces `qwen4-mac/data/quality/kl-oq4h-hc8.jsonl` (mean KL 0.02820, top-1 0.8749). |
| `topk-reduction/kl-<oQ4h arm>-dynk-<tau>.jsonl`, `dynk-<tau>-stats.json` | 5 each, 4 files; 1 object each | Same scoring on oQ4h-hc8 `-k8` with the dynamic-k hook (picks whose combine weight is below tau are zeroed, not renormalized; all 8 experts are still computed, so no speed). The stats file holds the realized mean k over prefill-shaped calls (tau 0.04, 0.06, 0.08, 0.10 give 7.99, 7.94, 7.56, 5.98). |
| `topk-reduction/speed-<arm>.jsonl` | 12 each, 10 files (120) | `../../topk-reduction.md`: `scripts/topk-run.sh speed` on the research build, one server start per arm, code prompts of 1K and 8K tokens, warm cache, c1, 256 output tokens, thinking off, MTP off and `mtp_fixed_depth: 1`, 3 rounds with the arm order rotated each round. Arms: oQ4h-hc8 and oQ4e at k 8, 7, 6, 5; oQ3.5h-hc8 k8; `oQ4e-mtp-k8-nofuse` is the k8 weights with the routed-decode patch off. Graded by `../../scripts/grade_topk.py`. Acceptance from the server MTP log. oQ4e k5 `mtp1/code/1k` ran at 222 tok/s with 64 cycles; the cause is not identified and it is not a speedup. Evidence: Measured (matched in time). |
| `low-rank/svd-bf16.jsonl` | 135 | `tools/optkit/svd_spectrum.py` on the BF16 reference (`../../low-rank.md`, 2026-12-06): one row per tensor: 30 GDN layers x 3 projections, 10 attention layers x 4, `lm_head`, and 4 PLE table shards of layer 1. Per tensor: stable rank, ranks for 90/99/99.9% energy, and for 8, 4, 3 and 2-bit round-to-nearest quantization its relative squared error, bytes, the smallest rank of equal truncation error and that rank's 4-bit factor bytes. Weight space only, factors' own quantization error not added. Evidence: Observed. |

The synthetic calibration text is word salad from small vocabularies. `oq4e-natural-seed0.jsonl` shows its
dead-expert counts and its concentration overstate those of natural text: do not read the synthetic dead experts as prunable.

## quality/

| file | rows | what |
|---|---|---|
| `kl-oq4h-hc8-ple3.jsonl`, `kl-oq4h-hc8-ple2.jsonl` | 5 each | `tools/quant_kl score` against the BF16 reference cache used for `qwen4-mac/data/quality/` (same 32,704 positions, top-64 plus tail, so a lower bound on full-vocabulary KL); one row per category plus `all`. Arms are the published oQ4h-hc8 with only the n-gram table requantized from the BF16 source to 3 and 2 bits (group 32, affine), every other tensor copied raw (`../ple-precision.md`). A 4-bit requantization of one source shard reproduced the published table bytes exactly. Evidence: Measured (one run each, no repeat, no interval). |

**Correction, 2026-12-05.** The rows of `expert-stats/oq4e-seed0.jsonl` first committed in 7074b2e used raw softmax
weights because `norm_topk_prob` was misread as false (`config.json` omits it; the config class defaults it to true).
Affected: `mass`, `cover_mass`, `tail_weight_mean`, `tail_weight`, `tail_mass_fraction`. Not affected: `count`,
`cover_count`, `dead`, `min_count`, `max_share`, `tail_share*`. Both expert-stats files were rerun with the flag read from
the loaded block (7368b1e); quote only the rerun.
