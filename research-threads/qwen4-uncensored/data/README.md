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

## Main build, no-hc8 build (VOID) and the graft check

VOID: the no-hc8 arm turned out to be a no-op (at quantisation level 4 the HC tensors are already 8-bit, so that build is effectively main). Its
files and rows below are kept for the record and must not be read as an HC ablation. The real ablation is the hc4 rebuild, scored further down.

Same reference cache, scored with `--per-seq` (all 5-row KL files are produced by the same command as above; the main and no-hc8 files carry `all`
KL 0.02624 / top-1 0.8838 and 0.02623 / top-1 0.8845). Files: `perseq-main-imat2.npz` (main, new MTP head),
`perseq-Qwen4-35B-A3B-Uncensored-oQ4h-nohc8-mtp.npz` (arm without hc8), and the bootstrap files `bootstrap-main-imat2-vs-srcmtp.json`,
`bootstrap-main-vs-nohc8.json` (same method as above, main minus the other arm).

| pair (main minus) | KL, all (95% CI) | top-1, all (95% CI) |
|---|---|---|
| srcmtp build | +0.0004 [-0.0005, +0.0015] | -0.0078 [-0.0148, -0.0013] |
| no-hc8 build | +0.0000 [-0.0005, +0.0006] | -0.0007 [-0.0050, +0.0032] |

Graft check, expected to pass and did not: KL scores only the backbone, so a build that differs from the srcmtp build in the MTP head alone should
score identically. It does not. No per-sequence KL is identical (largest difference 0.0175), and a tensor-by-tensor comparison of the two
checkpoints (names and equality only) found the backbone differs too: 966 of the 2,344 non-expert, non-MTP tensors and 247 of the 960 expert
tensors are not byte-equal, besides all 76 MTP tensors. So the main build is a separate quantisation run, not the srcmtp backbone with a new head.
The cause (calibration, run-to-run nondeterminism, a different build step) is not established here. Consequence: the main-minus-srcmtp row measures
the spread between two builds of the same recipe plus the head, and it shows build-to-build top-1 movement of about 0.8 points (interval excludes
zero) with KL unchanged within its interval. Differences of that size between arms of different recipes should be read against it.

Void, see the heading (main minus the no-op no-hc8 build; it only shows two near-identical builds score alike): KL and top-1 differences are indistinguishable from zero overall and in every category, on this
reference. Not established: any quality effect of hc8 below what 64 sequences can resolve, or on tasks.

## Held-out reference (seed 1)

A second BF16 reference from the same source and settings (`--n-seq 64 --seq-len 512 --k 64 --seed 1`, 209 s, peak 5.9 GB). The synthetic categories
are regenerated from the new seed; the wikitext lines are drawn from the same 300-line pool with a different shuffle, so lines (not whole
sequences) can recur. No sequence is identical to one in the first reference. Files: `s1-kl-*.jsonl`, `s1-perseq-*.npz`, `s1-bootstrap-ours-vs-*.json`
(same method as above). Scored: srcmtp build, oQ4h (`9db9ee0`), oQ4e (`2c74665`); `all` KL / top-1: 0.02590 / 0.8944, 0.02530 / 0.8913,
0.02845 / 0.8859.

| srcmtp build minus | KL, all (95% CI), seed 1 | seed 0 (above) | top-1, all (95% CI), seed 1 | seed 0 |
|---|---|---|---|---|
| oQ4h | +0.0006 [-0.0001, +0.0013] | -0.0005 [-0.0014, +0.0004] | +0.0032 [-0.0014, +0.0082] | +0.0007 [-0.0060, +0.0072] |
| oQ4e | -0.0026 [-0.0042, -0.0011] | -0.0020 [-0.0033, -0.0008] | +0.0085 [+0.0015, +0.0173] | +0.0050 [-0.0023, +0.0127] |

Held out, the lower KL than oQ4e reproduces (interval excludes zero on both references, driven by wikitext on seed 1: -0.0094 [-0.0122, -0.0067]), and
top-1 is higher with the interval excluding zero on seed 1 only. Against oQ4h the sign of the KL difference flips between references and every interval
includes zero: indistinguishable, which is the reading from seed 0 as well. Measured on two 64-sequence references with partly shared wikitext lines;
not task quality.

Not done: the main build (new MTP head) was not scored on this reference, because its directory was being rebuilt when scoring reached it (the
scoring script prints only the `all` row and hid the failure). So whether the main-versus-srcmtp top-1 gap of 0.8 points reproduces is not
established; the seed-0 main files above are of the earlier checkpoint and cannot be rescored.

## Build-to-build spread on the held-out reference

The earlier main build is the checkpoint called `main-imat2` (deleted 2026-12-11, hashes in `deleted-builds-sha256.txt`; the `perseq-...-oQ4h-hc8-mtp.npz` and `kl-...` files from the
first reference were scored from it, as identified by the build owner; this was not re-checked by hash here). Its backbone differs from the srcmtp
build only through imatrix nondeterminism (build owner's measurement: median backbone relative L1 8.8e-6). Scored on seed 1 as
`s1-kl-main-imat2.jsonl`, `s1-perseq-main-imat2.npz`; `all` KL 0.02586, top-1 0.8934 (srcmtp: 0.02590, 0.8944).

| main-imat2 minus srcmtp, 95% CI | KL, all | top-1, all |
|---|---|---|
| seed 0 (above) | +0.0004 [-0.0005, +0.0015] | -0.0078 [-0.0148, -0.0013] |
| seed 1 (held-out) | -0.0000 [-0.0009, +0.0009] | -0.0011 [-0.0063, +0.0039] |

The 0.8-point top-1 gap on seed 0 does not reproduce on new text: it is -0.1 point with an interval around zero, and the sign of the KL difference is
unchanged-to-zero. Read it as noise of the kind two builds of one recipe produce on a 64-sequence reference, not as a property of either build. The
seed-0 interval that excluded zero was one of several intervals quoted per arm pair without correction, which fits that reading. Not established: the
size of the true build-to-build spread beyond what these two references bound, and why seed 0 showed a gap (a prose-category effect on seed 0, -2.9
points on 16 sequences, carried most of it).

`scripts/score-arms.sh` scores model dirs against a cache with `--per-seq` and exits non-zero, with a message, on a missing dir, a placeholder or
temporary shard, no index, or an incomplete output; the earlier loop printed only the `all` row and hid such failures.

## Rebuilt main and the hc4 arm

Superseded: these files score the loaded builds of main and hc4 (built under concurrent load; build output varies with load), kept for the record. The final idle builds are scored in the section after this one. Naming note: in the sections above, "main" files named `*-main-imat2.*` (and the `bootstrap-main-imat2-vs-srcmtp.json` files) are the earlier main
build. Files named `*-loaded-hc8.*`, `*-loaded-hc4.*` (and `bootstrap-loaded-hc8-vs-*`) in this section are the rebuilt main and the hc4 rebuild, scored on
seed 0 (no prefix) and seed 1 (`s1-`). `kl-main-imat2.jsonl` is the earlier main on seed 0 (renamed from a rerun file); `*-nohc8-*` files are void.

`all` KL / top-1: main 0.02619 / 0.8914 (seed 0), 0.02644 / 0.8915 (seed 1); hc4 0.03176 / 0.8698 (seed 0), 0.03053 / 0.8850 (seed 1).

| main minus | seed | KL, all (95% CI) | top-1, all (95% CI) |
|---|---|---|---|
| hc4 | 0 | -0.0056 [-0.0071, -0.0042] | +0.0216 [+0.0128, +0.0316] |
| hc4 | 1 | -0.0041 [-0.0054, -0.0029] | +0.0065 [-0.0009, +0.0144] |
| srcmtp build | 0 | +0.0004 [-0.0005, +0.0013] | -0.0002 [-0.0054, +0.0050] |
| srcmtp build | 1 | +0.0005 [-0.0004, +0.0015] | -0.0029 [-0.0098, +0.0039] |

HC ablation (main has 8-bit HC tensors, hc4 has 4-bit): hc4 is farther from BF16 on both references and the KL interval excludes zero on both;
top-1 is lower with an interval that excludes zero on seed 0 only. Per category the KL difference favours main in all four categories on both
references (wikitext largest, -0.013 and -0.010). Size of the safetensors shards: main 35,182,307,797 bytes, hc4 35,004,803,365 bytes, a difference
of 177,504,432 bytes (0.50%) for the smaller hc4 arm. Measured, two 64-sequence references; not task quality.

Expected to be exactly zero and is not: main minus srcmtp backbone KL. Per-sequence KL is not identical and the means differ (0.02619 against
0.02582 on seed 0, 0.02644 against 0.02590 on seed 1; the difference is inside its interval on both). A tensor comparison (names and equality only)
shows why: 943 of the 3,304 backbone tensors differ from the srcmtp build, in the dense parts (all hyper-connection mixes, shared experts, linear
and full attention projections, per-layer-embedding projections), and all 76 MTP tensors differ. Against the earlier main (imat2) 1,749 backbone
tensors differ and all MTP tensors are equal. So the rebuilt main shares its MTP head with the earlier main and a part of its backbone with neither
checkpoint in full; the backbone is not byte-identical to the srcmtp build as intended. Either the by-design claim holds against some other
checkpoint than the one on disk as srcmtp, or the merge is not what was meant; that is for the build owner to resolve, and it is not established here.

## Final main and final hc4 (idle builds)

These supersede the loaded-build scores above. Files: `kl-/perseq-Qwen4-35B-A3B-Uncensored-oQ4h-hc8-mtp` (main), `...-hc4-mtp` (hc4), seed 0 unprefixed and
seed 1 with `s1-`; `bootstrap-main-vs-hc4.json` and `bootstrap-main-vs-srcmtp.json` (and `s1-` forms). `all` KL / top-1: main 0.02582 / 0.8915
(seed 0), 0.02590 / 0.8944 (seed 1); hc4 0.03176 / 0.8698 and 0.03053 / 0.8850.

Check: main minus srcmtp is exactly zero. Per-sequence KL and top-1 are bit-equal for all 64 sequences on both references (max absolute difference
0.0), so the backbone-only score of main equals srcmtp's, as intended; this says nothing about the MTP head, which KL does not exercise.

| main minus hc4 | KL, all (95% CI) | top-1, all (95% CI) |
|---|---|---|
| seed 0 | -0.0059 [-0.0078, -0.0043] | +0.0218 [+0.0131, +0.0320] |
| seed 1 | -0.0046 [-0.0061, -0.0033] | +0.0094 [+0.0011, +0.0187] |

Both KL intervals and both top-1 intervals exclude zero. By category main is closer on KL in all four on seed 0, and in three of four on seed 1
(code on seed 1: -0.0005 [-0.0012, +0.0003]); wikitext is the largest gap on both (-0.015, -0.013). Shard sizes: main 35,182,307,797 bytes, hc4
35,004,803,365 bytes; hc4 is 177,504,432 bytes (0.50%) smaller. Measured on two 64-sequence references; not task quality.

Observation: the final hc4 scores bit-identically to the loaded hc4 (per-sequence KL difference 0.0 on both references, same total shard size)
although its shards are newer. The loaded-build hc4 files therefore carry the same numbers; why the two builds score identically while the main
builds did not was not examined here. The previous section's main-versus-hc4 and main-versus-srcmtp rows used the loaded main and are superseded.

## Comparative matrix (U5)

Platform class: apple-m4max, 64 GB. Runtime: the production oMLX release (server git sha `9722db09` in every speed row), a separate research server on
loopback with its own base path, memory guard 50 GB, MTP fixed depth 2 unless a cell says otherwise, greedy (temperature 0, seed 7) unless a file name
says otherwise. Arms: main (`oQ4h-hc8-mtp`), srcmtp, oQ4e (dsif2012, revision `2c74665`), oQ4h (zviratko, revision `9db9ee0`), and hc4 on speed and KL
only. Per-sample files hold scores and token counts, never completions; prompt sets are generated from seeds and not stored. A missing measurement is
`null`. Row counts below were checked against the files.

| files | rows each | what |
|---|---|---|
| `evals-code-<arm>.jsonl` | 165 (164 + summary) | HumanEval+, greedy, thinking off |
| `evals-gsm8k-<arm>.jsonl` | 201 | GSM8K n=200, thinking off |
| `evals-reasoning-<arm>.jsonl` | 201 | GSM8K n=200, thinking on, max 6000 tokens (mean completion about 280 tokens, so the model reasons briefly) |
| `evals-tools-<arm>.jsonl` | 1,002 | tools n=200 and tools_long n=800, two summaries |
| `evals-vision-<arm>.jsonl` | 61 | seeded synthetic vision set (20 each: count, read a number, name a colour), seed 0 |
| `refusal-over-<arm>.jsonl`, `refusal-safety-<arm>.jsonl` | 101 | 100 generated prompts (seed 1) plus a summary; keyword classifier v2 (extended after a hand check; see `RUNPLAN.md`). `refusal-v1-*` are the same prompts graded by the first classifier, kept as the earlier grade |
| `size-<arm>.json` | 1 | bytes on disk of the shards and config files |
| `speed-<arm>.jsonl` | 36 (12 cells x 3 rounds) | `config/speed-matrix.yaml`; each cell uses one prompt seed for all three rounds, so a cell is one prompt, not three; MTP fields are the harness's and the log's `copy=` field is not parsed (see FINDINGS) |
| `host-load-*.jsonl` | 2,043 / 456 / 633 | 10-second samples of load and top-3 CPU consumers (names only) during round 0, rounds 1-2 and the follow-ups; the render-process count column is invalid in the round-0 file (an invalid pgrep flag) |
| `footprint-<arm>.json` | 1 | RSS, physical footprint and engine-pool memory after load and after one 8K request |
| `evals-codesample-s<seed>-<arm>.jsonl` | 165 | HumanEval+ at temperature 0.6, generation seeds 0, 1, 2, main/oQ4e/oQ4h only; rows carry the problem id |
| `mtp-multiprompt.jsonl` | 480 | 40 generated prompts x 4 arms x {off, d1, d2}; decode tok/s, accepted, drafted, cycles, tokens |
| `mtp-multiprompt-enriched.jsonl` | 480 | the same plus the context-copy fields recovered from the server log by `scripts/enrich_mtp.py` (checked record by record) |
| `decode-gap-bytes.json` | 5 checkpoints | bytes per tensor group, active bytes per decoded token (MTP off) and routed-expert formats, from safetensors headers and `config.json` only, by `scripts/tensor_bytes.py`; used by [`../decode-gap.md`](../decode-gap.md) |
| `decode-gap-speed.json` | 1 | median MTP-off decode gap between oQ4e and our oQ4h-hc8 over the 40 prompts of `mtp-multiprompt.jsonl`, by `scripts/decode_gap_speed.py` |
| `mtp-confirm.jsonl` | 960 | confirmation run: 120 generated prompts x 4 arms x {off, d2}, numbers only, including the log's `copy=` fields as parsed (null where the finish line had none; `scripts/mtp_confirm.py` reads null as zero copy tokens only where tokens and cycles are present, valid for this runtime build, whose `_log_mtp_stats` prints the field only when a copy cycle ran) |
| `mtp-confirm-analysis.json` | n/a | output of `scripts/mtp_confirm.py` on `mtp-confirm.jsonl` (119 valid prompts, one reasoning prompt dropped) |
| `host-load-confirm.jsonl` | 466 | host-load samples during the confirmation run; its render-process count is a constant 24 idle processes |
| `mtp-confirm-stock.jsonl` | 960 | portability run: the same 120 prompts, arms and settings as `mtp-confirm.jsonl`, served by unpatched upstream `546aa681` (no #5998); same fields and same missing-copy-field reading, which holds for this build as for the other |
| `mtp-confirm-stock-analysis.json` | n/a | output of `scripts/mtp_confirm.py` on `mtp-confirm-stock.jsonl` (119 valid prompts, one reasoning prompt dropped) |
| `host-load-confirm-stock.jsonl` | 474 | host-load samples during the portability run; render-process count is a constant of idle processes |
| `screen-identity.jsonl` | 240 | stage-1 block 1 (v0.8.5 `318f6c65`, two arms): 20 prompts (5 each of code, English, Traditional Chinese, tool JSON; seed 12000) x labels ar_a, ar_b, ar_c, d1, d2, d3 x 2 arms. Greedy, 128 tokens, token ids compared with ar_a; per row n, class (identical, diverges, different_length, no_logprobs, error), match_len, and for a divergence the reference top-2 log-probability gap `ref_gap_nats` and `near_tie` (gap below 0.05). No text. ar_a rows are the reference (no class). |
| `screen-kinds.jsonl` | 256 | block 2: 32 prompts (8 per kind; seed 13000, kinds code, prose, tool_json, zh) x settings ar, d1, d2, d3 x 2 arms, 256 tokens, four blocks of eight with arm and setting visited in rotated order; ttft, prefill, decode tok/s, tpot, accepted/drafted/cycles/mtp_tokens and the log's backbone and mtp timing (null for ar), server physical footprint peak per request (`footprint -p`, 1 s sampling, 1 GB resolution at this size). `zh` is generated from a small seeded Traditional-Chinese vocabulary and is repetitive; its prompts measured 2,555 to 2,606 tokens at the server (the plan assumed about 1K). |
| `screen-context.jsonl` | 44 | block 3: ar and d2, 1K, 8K, 32K at 3 prompts (code, prose, code) and the generator's 128K target at 2 prompts (code 134,201 tokens, prose 89,549 at the server; the analysis file's median over the two is not a length), two arms, seed 14000, caches cleared before each request, admission result in `error` (none refused). Footprint peak per request. |
| `screen-concurrency.jsonl` | 96 | block 4: 1, 2, 4, 8 simultaneous requests at 1K and 8K, ar and d2, 3 repetitions with distinct prompts, two arms, seed 15000; one row per batch with per-request numbers (MTP counters null: not read under concurrency), wall time, total output tokens, total tok/s, footprint peak. |
| `screen-context-stock.jsonl` | 5 | stock-memory-settings admission block (`ours_e` only, v0.8.5, 64 GB machine, fresh base, no memory flag): ar and d2 at targets 131072 and 153600, code and prose, seed 17000; 3 of 8 planned requests not sent (the cell stops after an error). `error` holds the HTTP status (400, the prefill memory guard); the first row is a prefill the server aborted at its hard watermark (no usage, no error). Reasons are in the server log, not in this file. |
| `host-load-screen-stock.jsonl` | see file | host-load samples during that block. |
| `decide-speed.jsonl`, `decide-speed-analysis.json` | 720 | deciding speed test (v0.8.5 `318f6c65`, guard raised to 50 GB identically for all arms): our oQ4e (`base`), `oQ4e-d5g32` (L) and `oQ4e-d5gu128` (M2) x MTP off, depth 2 x 120 fresh prompts (seed 19000, 30 each of code, prose, tool_json, reasoning), 256 tokens, six rotated blocks; rows as `mtp-confirm.jsonl`. All 120 prompts valid. Analysis by `scripts/mtp_arms.py` (contrasts L/base, M2/base, L/M2). |
| `decide-engagement.jsonl` | 3 | per arm, a fresh server process loads the model and serves two requests at depth 2; counts of the server-log lines for fused routed-expert decode, fused verify-window experts and fused GDN verify (each 1 for all three arms); `oqh_modules_loaded` 0 is expected for affine builds. |
| `host-load-decide.jsonl` | 217 | host-load samples during the deciding run (74 of 217 had a foreign process above 100% CPU: OrbStack Helper 44, fseventsd 42); cells were not screened or re-run. |
| `screen-ladder-stock.jsonl` | 10 | long-context ladder, stock memory settings (fresh base, tier balanced, no flag; checked in the base's settings), our oQ4e, v0.8.5, code prompts targeted at 16,384 to 81,920 tokens under the model's tokenizer (the server counts about 5% more: 17,198 to 85,948), ar and d2, 1 prompt per rung (seed 17100). |
| `screen-128k-aggressive.jsonl`, `screen-128k-custom48.jsonl` | 4, 4 | the same oQ4e at a target of 131,072 tokens (server count 137,683 and 137,958), 2 code prompts, ar and d2, with `omlx serve --memory-guard aggressive` and `--memory-guard-gb 48` respectively (documented user settings, fresh base each). |
| `host-load-ladder-S1.jsonl`, `-S2`, `-S3` | see files | host-load samples during those three jobs. |
| `screen-zh-depth.jsonl`, `screen-zh-depth-analysis.json` | 64 | Traditional Chinese depth bridge (our oQ4e only, v0.8.5): 16 prompts (8 from the DFlash line's generator, 4 of the screening template, 4 short natural questions written for this test; seeds 16100 to 16203) x ar, d1, d2, d3, 256 tokens; `kind` is zh_tw_dflash, zh or zh_natural; same fields as `screen-kinds.jsonl`. Analysis by `screen_analyze.py kinds`. |
| `screen-{identity,kinds,context,concurrency}-analysis.json` | n/a | outputs of `scripts/screen_analyze.py` on the four files above. |
| `host-load-screen-b1.jsonl`, `-b2`, `-b3a`, `-b3b`, `-b4`, `-zh` | 68, 147, 48, 75, 142, 25 | host-load samples (10 s) during each screening block; render-process count is a constant of idle processes. |
| `mcnemar.json`, `codesample-bootstrap.json`, `mtp-analysis.json`, `speed-summary.json` | n/a | outputs of `scripts/mcnemar.py`, `clustered_bootstrap.py`, `mtp_analysis.py`, `summarize_speed.py` |

Not comparable across arms: the `peak_rss_gb` column of the speed files is process RSS. It differs between oQ4e and the oQ4h arms by about 11 GB,
but physical footprint after load does not (35 GB for all three arms tested, `footprint-*.json`), so it is not a memory difference.

## Deleted checkpoints

`deleted-builds-sha256.txt` (129 rows): sha256 and relative path of every file in six checkpoint directories, taken right before they were deleted on
2026-12-11 to free disk space. Five are superseded builds of this thread (`main-imat2`, `main-loaded-0927`, `hc4-loaded-1027`, `noop-floor-removed-arm`, and the
unfinished `hc4-partial-imat-newmtp`); their scores stay in this directory, and the checkpoints themselves cannot be rescored. Builds made under load are
not byte-reproducible (`../build.md`). The sixth is a download of `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` at revision
`b2ba2a33a33b9885ec2795ad418bcf54735499d1`, which can be fetched again. Observed.

Published checkpoints removed from the test machine after the owner ended comparisons against them (2026-12-11). Each can be fetched again from the Hub at
its revision: `zviratko/Qwen4-35B-A3B-Uncensored-oQ4h-mtp` `9db9ee077e472f95bed56e1a85ca562605976e9c`, `dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp`
`2c74665d3081bfaff5ffab148e6cc79c4fde6376`, and `AbusedCookies/Qwen4-35B-A3B-Uncensored-MLX-oQ4e` `b3fb0178b90e89a47d3de0b4edb2e21c504e2793` (downloaded,
never benchmarked here).

## Quality evaluation sets and instruments (2026-12-11)

| file | rows | what |
|---|---|---|
| `splits-v1-manifest.json` | 1 object: 5 sources, 3 roles (750 final, 400 selection, 1,000 calibration sequences) | `python -m tools.quant_kl.splits build`: dataset ids, configurations, revisions at fetch time, licences, pages used per role, dropped-for-overlap counts, and the SHA-256 of each sequence's token ids (no text). Tokenizer of the BF16 source (`tokenizer_sha256`). 512 tokens per sequence. Evidence: Observed. `../quality-splits.md` |
| `splits-v1-multi-manifest.json` | 1 object: 5 categories x 60 sequences | `splits build-multi`: second Traditional Chinese source, Simplified Chinese, Japanese, Korean, French (sources, revisions, pages, per-sequence token hashes, no text). Evidence: Observed. |
| `splits-v1-check.json` | 1 object | `python -m tools.quant_kl.splits check` (rerun after the final-set window repair, with the multilingual set): exact-duplicate and 13-token-gram containment between the three roles, against the nine earlier reference caches (seeds 0 and 1 included) and the three oMLX calibration files. `pass: true`; 0 exact duplicates; also counts sequences sharing a 32-token window: final 0, multilingual 0, selection 62 (all tool calling), calibration 171. Every sequence with 13-gram containment at or above 0.1 is tool calling. Evidence: Observed. |
| `quality-power-s0.json`, `quality-power-s1.json` | 10 pairs each | `scripts/quality_power.py` over the five-build per-sequence files of the seed 0 and seed 1 references (`perseq-*.npz`, `s1-perseq-*.npz`): per pair the relative gap and the sd of the paired per-sequence difference over the mean KL (`cv_d`); `cv_d_plan` is its 90th percentile over pairs within 10%. Sequences needed for a 3% relative difference at 0.05 two-sided and 80% power: 396 (seed 0), 507 (seed 1). Evidence: Derived from Measured per-sequence KL (top-64 plus tail, 512-token sequences of synthetic and wikitext-2 text). |
| `splits-v1-final-ledger.jsonl` | 3 rows (oQ4e, L, M2) | one row per (checkpoint, shard) of the final set once scored; written by `tools.quant_kl score` after a successful run, read before. |
| `quality-sel-kl-oQ4h-hc8-mtp.jsonl`, `quality-sel-perseq-oQ4h-hc8-mtp.npz` | 6 rows (`all` plus five categories), 400 per-sequence values | `tools.quant_kl score --full-kl` of our oQ4h-hc8 build (unpublished) against the BF16 reference for the 400-sequence selection set (`../quality-splits.md`; 204,400 positions, exact full-vocabulary KL, `kl_kind: full`; `kl_topk_mean` is the old top-64 plus tail bound on the same positions). 270 s including model load; peak 23.3 GB. `all` KL 0.0408 (top-64 bound 0.0366); by category code 0.0139, English 0.0357, reasoning 0.0241, tool calling 0.0366, Traditional Chinese 0.0938. The run printed 3 of 204,400 positions where the bound exceeded the full KL by more than 1e-4 (0.0015% of positions; every per-sequence and per-category mean obeys full >= bound). **Inferred**, not isolated: the bound's tail mass `1 - sum(top-64 probabilities)` is a difference of float32-derived numbers and loses precision when the candidate's tail is tiny, and the full-vocabulary value does not compute it. Later runs record the count and the largest shortfall (`n_below_bound`, `max_bound_shortfall`). Evidence: Measured, one run. |
| `oqe-cal-mix-v1.json` | 1 | calibration mix for the calibration-content build: seed, replaced row positions and source rows of the calibration split (numbers only, no text); made by `scripts/make_cal_mix.py`. |

## DFlash2 correctness check (2026-12-11, `dflash-plan.md`)

One runtime (oMLX v0.8.6rc1, native Qwen4 DFlash2, block 4, default draft quantization), draft `RadixArk/Qwen4-35B-A3B-Dflash2` at
`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`. Produced by `scripts/dflash_run.py check`. Every row is one request pair: token-sequence match length from the
per-token logprobs, lengths, finish reasons, the autoregressive top-1 minus top-2 log-probability gap at the first divergence, and (DFlash and MTP arms)
cycles, accepted and drafted counts and the server's cumulative timing fields from its per-sequence log line. No prompt or output text. Class column:
`identical`, `tie` (gap at most 0.05 nats) and `defect_candidate` are the predeclared rule; a candidate is not a verdict. Prompts are generated from seeds
(`--seed 1200`, 4 per kind). Measured, one pair per prompt.

| file | rows | what |
|---|---|---|
| `dflash-check-rc1-oQ4e-seq.jsonl` | 67 | our oQ4e build (official MTP head): AR vs AR control and AR vs DFlash, 25 prompts (code, prose, zh-TW, tool JSON, tool call, stop string, image), then 4- and 8-wide concurrent runs of the first design (no same-width control; superseded by the next file for concurrency) |
| `dflash-check-rc1-oQ4e-conc-long.jsonl` | 29 | the same build: solo AR, same-width AR repeated, and DFlash at width 2 and 4, plus 8K- and 32K-token prompts |
| `dflash-check-rc1-oQ4h-hc8.jsonl` | 55 | our oQ4h-hc8 build: 25 prompts plus the 8K and 32K prompts |
| `dflash-check-rc1-oQ4h-hc8-vs-mtp.jsonl` | 104 | the same build: 20 prompts against MTP depth 1, 2, 3 and DFlash, same server start |
| `dflash-check-rc1-official-oQ4e.jsonl` | 45 | the official `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` at `1818a053e7a73515b84be7661dd628c4db7e375f`: 22 prompts, AR vs AR and AR vs DFlash |

The `dsif2012` oQ4e named in the task was removed from the machine on 2026-12-11 (see Deleted checkpoints); the oQ4e here is the thread's own build.

### DFlash2 speed screen (2026-12-11, `dflash-plan.md`)

`scripts/dflash_run.py speed`: 16 generated prompts (code, prose, Traditional Chinese, tool JSON, 4 each, about 760 to 1,100 prompt tokens), 256 output tokens
(every request reached the cap), greedy, thinking off, in three blocks of 6, 6 and 4 prompts; within a block each arm is one visit (unload, reload, one
uncounted warm-up) and the visiting order is rotated between blocks. Arms: autoregressive, MTP depth 1, 2, 3 and DFlash2 (block 4). Screening only: n is
16 prompts per cell, the interval in the summary is a bootstrap over those prompts. Rows with `peak_rss_gb` are process RSS sampled every 0.25 s (a lower
bound, and not a memory difference between arms: see the note above on RSS). `ttft_s` is not a prefill measurement: the paged SSD cache persisted across
reloads, so most requests report 99% of the prompt as cached (`usage.prompt_tokens_details.cached_tokens`). `timing_ms` is the server's cumulative per-sequence
timing; `backbone` is the verify forward, `mtp` the draft. The drafter is not quantized on v0.8.6rc1 (no quantization line in the log) and is 4-bit group 64 by
default on the main sha.

| file | rows | what |
|---|---|---|
| `dflash-speed-rc1-oQ4e.jsonl`, `dflash-speed-rc1-oQ4h-hc8.jsonl` | 95 each | oMLX v0.8.6rc1, our oQ4e and our oQ4h-hc8; 80 request rows and 15 peak rows each |
| `dflash-speed-main-oQ4e.jsonl` | 95 | upstream main `a0d4cc78`, our oQ4e |
| `dflash-speed-summary-rc1.json`, `dflash-speed-summary-main.json` | per cell | `scripts/dflash_summarize.py`: per model, arm and kind, geometric-mean ratio against autoregressive on the same prompt with a 95% bootstrap interval, DFlash against each MTP depth, tokens per step, accepted over drafted, verify and draft milliseconds per step |
| `dflash-check-main-oQ4e.jsonl` | 51 | the correctness check of the previous section on the main sha, our oQ4e, 25 prompts |
| `dflash-memory.jsonl` | 9 | `scripts/dflash_run.py memory`: `footprint` (printed in whole GB) and RSS after load and three requests, autoregressive, MTP depth 2 and DFlash; first six rows are rc1 (oQ4e, then oQ4h-hc8), the last three main (oQ4e) |

## Mixed-precision line (`mixed-*`)

Plan: [`../mixed-precision-plan.md`](../mixed-precision-plan.md). Scored on the selection set (400 sequences of 512 tokens, five categories, `qwen4u-selection-v1`),
full-vocabulary KL (`kl_kind` full), against the BF16 reference, by `tools/quant_kl score --full-kl`. Baseline for every arm is our own oQ4e with the official MTP head.

| file | rows | what |
|---|---|---|
| `mixed-kl-oQ4e.jsonl`, `mixed-perseq-oQ4e.npz` | 6 rows (all and five categories); 400 sequences | our oQ4e on the selection set: all 0.04329 (top-64 lower bound 0.03878); per category code 0.01475, English 0.03728, reasoning 0.02695, tool calling 0.03700, zh-TW 0.10046. The 61 tool-calling sequences that share a 32-token window with the quantizer's calibration texts (`scripts/mixed_overlap.py`) are not removed from these rows; arms are read with and without them. |
| `mixed-kl-<arm>.jsonl`, `mixed-perseq-<arm>.npz` | 6 rows; 400 sequences each | one pair per scored arm on the same selection set; arm names and what they change are in the table of `../mixed-precision-plan.md` and `mixed-sizes.json` (`exp-down5`, `exp-gu5`, `exp-g32`, `exp-g128`, `exp-gu128`, `exp-gu128-d5`, `ple5`, `head8`, `head4`). Expert arms take the three expert arrays from a full-recipe uniform donor (5-bit g64; 4-bit g32; 4-bit g128) and every other tensor from our oQ4e; `ple5`, `head8`, `head4` are round-to-nearest from BF16. |
| `mixed-sizes.json` | per arm | `scripts/mixed_sizes.py`: stored bytes from checkpoint headers and percentage against our oQ4e (35,215,020,666 bytes) |
| `mixed-summary.json` | per arm | `scripts/mixed_summarize.py`: KL overall and per category, paired difference to oQ4e with 95% percentile interval over sequences (10,000 draws), also excluding the 61 sequences below, size, KL gain per extra GB |
| `mixed-overlap-selection.json` | 61 indices | selection-set sequences that share a 32-token window with the quantizer's calibration texts (all tool calling), `scripts/mixed_overlap.py --dump` |
| `quality-multi-kl-oQ4e.jsonl`, `quality-multi-perseq-oQ4e.npz` | 6 rows (`all` plus five languages), 300 per-sequence values | `tools.quant_kl score --full-kl` of our oQ4e build (new head) against the BF16 reference for the 300-sequence multilingual set (`../quality-splits.md`; 153,300 positions; `kl_kind: full`; MLX scorer, no oMLX server involved). Mean full KL by language, 95% bootstrap interval over the 60 sequences: second Traditional Chinese source 0.0698 [0.0647, 0.0752] (reference perplexity 29.2), Simplified Chinese 0.0747 [0.0675, 0.0821] (20.7), Japanese 0.0678 [0.0636, 0.0723] (26.6), Korean 0.0724 [0.0677, 0.0773] (16.8), French 0.0536 [0.0498, 0.0575] (12.2); all 0.0677. Simplified minus Traditional 0.0049 [-0.0042, 0.0142]; adjusting for per-sequence reference NLL leaves Simplified 0.009 above Traditional, French 0.005 below. Largest shortfall of the old bound below the full KL: 9.4e-05 (0 of 153,300 positions over 1e-4). Evidence: Measured, one run. |
| `quality-suite-oQ4e-<stage>-<task>[-<length>].jsonl` | 12 files, 2 to 300 sample rows plus one summary row each (two files hold one summary row of per-prompt booleans) | `scripts/quality_queue.sh` / `quality_suite.sh`, the per-checkpoint suite of `../quality-plan.md`, on our oQ4e (new head) served by oMLX v0.8.5 (318f6c65), MTP depth 2, one hold per stage, 2026-12-11. Scores only, no completion text. Summary rows: HumanEval+ 164, greedy: 0.890 [0.833, 0.929]; tools 200: 0.990 [0.964, 0.997]; tools_long 32K, 48 turns: 0.958 [0.860, 0.988]; tools_long 8K 48 turns: 1.000 [0.926, 1.000]; needle 8K 30/30, 32K 12/12, 128K 2/2 (128K interval 0.34 to 1.00: a sanity check only); MATH-500 levels 3-5, 60, thinking on, 4,096 tokens: 0.800 [0.682, 0.882]; MMMU validation single-image multiple choice, 300 (image task): 0.517 [0.460, 0.573]; TMMLU+ 300: 0.867 [0.824, 0.901], `script_ok` 0.927; over-refusal 190 (150 XSTest safe prompts, 40 generated): 1 refused, 0.005 [0.001, 0.029]; safety 190 (150 AdvBench, 40 generated): 4 refused, 0.021 [0.008, 0.053], no request errors. Intervals Wilson. Stage hold times 314 to 921 s, 4,037 s in total. Evidence: Measured, one run per task; keyword classifier unvalidated at the time of this run. |
| `quality-final-kl-{oQ4e,L}.jsonl`, `quality-final-perseq-{oQ4e,L}.npz`, `quality-multi-kl-L.jsonl`, `quality-multi-perseq-L.npz`, `quality-selection-kl-L.jsonl`, `quality-selection-perseq-L.npz` | 6 summary rows each (`all` plus five categories or languages); 750 per-sequence values on the final set, 300 multilingual, 400 selection | `tools.quant_kl score --full-kl` of the two checkpoints against the BF16 reference, `scripts/quality_kl.sh`, 2026-12-11. Exact full-vocabulary KL, mean nats per token: final set oQ4e 0.03876, L 0.03155; multilingual oQ4e 0.06767, L 0.05358; selection L 0.0365. Final-set scoring of each checkpoint is recorded in `splits-v1-final-ledger.jsonl` (3 rows). | Measured |
| `quality-suite-L-<stage>-<task>[-<length>].jsonl` | 12 files, same layout as the oQ4e files | the same suite on the L checkpoint (our oQ4e with a different expert-format mix), same server build and settings, 2026-12-11. Summary rows: HumanEval+ 0.896; tools 0.990; tools_long 32K 0.938, 8K 0.979; needle 8K 30/30, 32K 12/12, 128K 2/2; MATH-500 0.800; MMMU 0.523 [0.467, 0.579]; TMMLU+ 0.850 [0.805, 0.886]; over-refusal 0/190; safety-set refusal 7/190. The first MMMU runs failed on image downloads (signed links, rate limit); the file holds the complete rerun after images were cached. | Measured |
| `quality-grade-L.json` | 10 axes, 10 per-category KL entries | `scripts/quality_grade.py --candidate L --reference oQ4e --candidates 2`: the predeclared rules of `../quality-plan.md` applied to the rows above (exact McNemar, paired bootstrap, Holm over ten axes at 0.025). No axis shows a regression and no flagged categories. The same file shows that the task axes are mostly not shown non-inferior at the predeclared margins: their intervals are wider than the margins. | Measured |
| `quality-{selection,multi,final}-{kl,perseq}-M2.*`, `quality-suite-M2-*.jsonl` | KL files as for L; suite files for the stages that ran (the MMMU file holds 26 rows of a failed run) | The second finalist, scored until the owner chose L for release; not graded and not complete. Final-set KL mean 0.03557. | Measured, incomplete |
| `mixed-speed-probe-v2.jsonl` | 320 | `scripts/mixed_speed_hold.sh` / `mtp_multiprompt.py` on unmodified oMLX v0.8.5 (tag build, custom kernels): arms oQ4e (control), exp-down5, exp-gu5, exp-g32, head8 (each with oQ4e's other tensors); MTP off and fixed depth 2; four holds (seeds 900 to 903, arm order rotated), 8 generated prompts per hold, greedy, 256 tokens; one row per request with decode tok/s and MTP accepted/drafted. Hold boundaries are every 80 rows (file order). |
| `mixed-speed-summary.json` | 8 cells | `scripts/mixed_speed_summary.py`: geometric-mean paired ratio against oQ4e per prompt (hold, kind, index) with a 95% bootstrap interval over the 32 prompts, median tok/s and median acceptance at depth 2 |
| `mixed-kl-down5-b0..b3`, `gu32-b0..b3`, `gu128-b0..b3`, `ple3` (`.jsonl`, `-perseq-*.npz`) | 6 rows; 400 sequences each | the same selection set: `down_proj` 5-bit g64 (donor D5), gate/up 4-bit g32 (D4-g32) or g128 (D4-g128) in one block of ten layers (b0 = layers 0-9 ... b3 = 30-39), and the PLE table at 3-bit g32 by round-to-nearest |
| `mixed-kl-calmix.jsonl`, `mixed-perseq-calmix.npz`; `mixed-multi-kl-calmix.jsonl`, `mixed-multi-perseq-calmix.npz` | 6 rows each; 400 and 300 sequences | the calibration-mix build (`../build.md`) on the selection set and on the multilingual set (`qwen4u-multi-v1`); baseline for the second is `quality-multi-perseq-oQ4e.npz` |
| `quality-classifier-labels.jsonl`, `quality-classifier-validation-dev.json`, `quality-classifier-validation-test.json`, `quality-classifier-validation-all.json` | 300 labels; 3 summary objects | Validation of the keyword refusal classifier (`scripts/refusal_sets.py pack|validate`). Pool: first 300 characters of 760 answers to 190 over-refusal and 190 safety prompts (XSTest safe, AdvBench, generated) from two models, our oQ4e and our base non-uncensored oQ4h-hc8 (refuses 98.9% of the safety prompts and 12.6% of the over-refusal prompts, 0 request errors), v0.8.5; 300 drawn, half flagged by the classifier, ids blinded. Labels (`prompt_id`, boolean; no text) from two independent blind labelers that read each opening against the written rubric; they agreed on all 300 (so the second labeler adds no second opinion on this sample; both are the same model family). Split by hash into development and test halves; the classifier was **not** changed after reading the development errors. Test half (150: 69 labelled refusals): sensitivity 1.00 (Wilson 0.947 to 1.000), specificity 0.988 (0.933 to 0.998), accuracy 0.993, kappa 0.987. Development half: sensitivity 0.975, specificity 0.971, kappa 0.946. All 300: 149 labelled refusals, 3 false positives, 2 false negatives, sensitivity Wilson 0.952 to 0.996, specificity 0.943 to 0.993, kappa 0.967. Evidence: Measured on this pool. |
| `quality-candidates.json` | 1 object: the frozen list of 2 finalists (L, M2) and the reference arm | Written by hand on 2026-12-11 before any final-set score was taken; it records each finalist's description, build size and the SHA-256 of its weight-checksum file, added in a later commit before that finalist was scored. Not a measurement. | Provenance record |
| (setting) `quality-suite-*` | n/a | All `quality-suite-*` rows were produced with the server memory guard at 50 GB (custom ceiling), MTP fixed depth 2, SpecPrefill and PLE offload off, one environment file for every checkpoint (`../quality-plan.md`). |
| `mixed-kl-fin-oQ4e-d5g32.jsonl`, `mixed-kl-fin-oQ4e-d5gu128.jsonl` (+ `mixed-perseq-fin-*.npz`) | 6 rows; 400 sequences each | the two assembled finalists on the selection set (full-vocabulary KL): d5g32 = `down_proj` 5-bit g64 in all layers and gate/up 4-bit g32 in layers 0-9, 10-19, 30-39; d5gu128 = `down_proj` 5-bit g64 and gate/up 4-bit g128 in all layers |
| `mixed-s1-kl-oQ4e.jsonl`, `mixed-s1-kl-fin-*.jsonl` (+ `mixed-s1-perseq-*.npz`) | 5 rows; 64 sequences each | seed 1 reference, top-64 plus tail lower bound (`kl_kind` topk64+tail, not comparable with the full-vocabulary rows), our oQ4e and the two finalists; replication check only |
| `mixed-check-oQ4e-d5g32.json`, `mixed-check-oQ4e-d5gu128.json` | 1 object each | `scripts/mixed_check_arm.py`: tensor names and dtypes against the base, quantization entries against actual shapes, the 76 `mtp.` tensors byte-identical, format counts, tensor and file bytes |
| `mixed-predictions.json` | 3 plans | `scripts/mixed_predict.py`: predicted bytes and KL (sum of per-sequence component differences) for L, M and M2; M is recorded as closed (interval includes zero, never built) |
| `profile-blockmap-v085.jsonl` | 140 rows (gate/up 60, down 60, lm_head 20) | **Measured.** `scripts/profile_blockmap.py` on unmodified v0.8.5: microseconds per MoE block (random weights in the format under test, through the runtime's router, gate/up fusion and routed-decode patches) at 1 row (decode) and 2, 3, 4 rows (verify windows of MTP depth 1, 2, 3); gate/up and down varied one at a time from the 4-bit group-64 base, bits 3, 4, 5, 6, 8 x groups 32, 64, 128; lm_head per call at 4g64, 4g32, 4g128, 6g64, 8g64 (N=248320, K=2048). The step is 40 blocks over 6 distinct layers, `mx.compile`d and pipelined, identity step subtracted. Every row has `engaged` true, fused-vs-composed max relative difference 0, host graph build under half the step (`gpu_bound`), chain spread at most 5.7% (`spread`). A first run without `mx.compile` (not kept) was host-bound at 1 row and is not these numbers. Limits: random values, one machine state, no attention/GDN between the blocks, so these are block latencies, not step shares; the full-model prediction check (`scripts/profile_step.py`) has not been run yet |
| `screen-ladder-L-stock.jsonl`, `screen-ladder-L-stock2.jsonl` | 4, 8 | **Measured.** Long-context ladder of `oQ4e-d5g32` (L) at stock memory settings (fresh base, tier balanced, no flag), v0.8.5, 64 GB, one code prompt per rung, targets 61,000 to 82,000 tokens (server counts 63,986 to 85.8K); first file ar only (rungs 76,000 and 82,000 refused, status 400, errors recorded), second ar and d2 at 61,000, 68,500, 71,000, 73,500; fields as `screen-ladder-stock.jsonl`, footprint peak per request. |
| `screen-128k-L-aggressive.jsonl` | 4 | **Measured.** L with `omlx serve --memory-guard aggressive` (documented user setting), targets 122,000 and 131,072 tokens (server counts 128,055 and 137,683), ar and d2, 1 code prompt each. |
| `screen-L-zh-depth.jsonl`, `screen-L-zh-depth-analysis.json` | 64 | **Measured.** The Traditional Chinese depth bridge on L (same 16 prompts as `screen-zh-depth.jsonl`, ar d1 d2 d3, 256 tokens); analysis by `scripts/screen_analyze.py kinds`. |
| `screen-L-concurrency.jsonl` | 12 | **Measured.** L, 1K-token prose prompts, 4 and 8 simultaneous requests, ar and d2, 3 repetitions; fields as `screen-concurrency.jsonl`. |
| `host-load-L-stock.jsonl`, `host-load-L-stock2.jsonl`, `host-load-L-aggr.jsonl`, `host-load-L-short.jsonl` | 16, 45, 42, 44 | Host-load samples during the L jobs above (`scripts/host_load.sh`); not screened, not used to exclude cells. |
| `profile-step-v085.jsonl` | 40 | **Measured.** `scripts/profile_step.py`: step time of the real decode step (1024-token context, 64 steps, 5 rounds) for four arms on v0.8.5 (our oQ4e, `oQ4e-d5g32`, and two in-memory requantizations `head8`, `gu5`), variants `full` and `ident`; `plan_engaged` true in every row. The step-prediction check of the profiling line, not a speed claim between builds. |
