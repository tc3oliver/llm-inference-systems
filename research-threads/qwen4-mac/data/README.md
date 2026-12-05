# Qwen4 Mac thread data

One machine (`platform: apple-m4max`, 64 GB), oMLX `46a31ded`, base model
Qwen/Qwen4-35B-A3B revision `849378c8`. Candidates were built with two local oMLX
patches; `../release/notes-oq3.5h-hc8.md` describes them. Nothing here is smoothed
or back-filled. An unmeasured field is `null`.

## quality/

| file | rows | what |
|---|---|---|
| `oq4e-incumbent.jsonl` | 567 | `evals/` on mlx-community/Qwen4-35B-A3B-oQ4e-mtp (`1818a053`): 564 per-sample scores, 3 summaries (tools n=200, GSM8K n=200, HumanEval+ n=164); greedy, thinking off. |
| `oq3.5e.jsonl` | 567 | Same tasks and settings, oQ3.5e. |
| `oq3.5h-hc8.jsonl` | 567 | Same tasks and settings, oQ3.5h-hc8 (the first published arm). |
| `oq4h-hc8.jsonl` | 567 | Same tasks and settings, oQ4h-hc8 (the second published arm, `../release/DECISION-oq4h.md`). |
| `compat-main/compat-tools-*.jsonl` | 201 each, 2 files | `evals.run --tasks tools --n 200 --seed 0 --no-thinking` on oQ3.5h-hc8 and oQ4h-hc8 served by stock upstream oMLX main `020e17c5` (2026-12-05), to check that the checkpoints load and score on a later oMLX than the one they were built with. Same task, seed and n as `oq3.5h-hc8.jsonl` and `oq4h-hc8.jsonl` (oMLX 46a31ded): tools score 0.920 and 0.950 on both builds. 200 sample rows plus one summary row; scores only, no output text. |
| `vision/vision-*.jsonl` | 61 each, 3 files | `evals.run --tasks vision --n 60 --seed 0 --no-thinking` (2026-12-05, oMLX 46a31ded, one session): a seeded synthetic image task generated locally (20 each of counting one colour's shapes, reading a 4-6 digit number, naming a single shape's colour), exact-match scoring, 60 case rows plus one summary row. Images and prompts are not stored. |
| `kl-oq4e.jsonl`, `kl-oq3.5e.jsonl`, `kl-oq3.5h.jsonl`, `kl-oq3.5e-hc8.jsonl`, `kl-oq3.5h-hc8.jsonl`, `kl-oq4h-hc8.jsonl`, `kl-oq4h-hc8-t8x.jsonl`, `kl-oq4h-hc8-t8.jsonl` | 5 each | `tools/quant_kl` against the streamed BF16 reference: one row per category (code, prose, tool_json, wikitext, 8,176 positions each) plus `all` (32,704). Top-64 plus a tail bucket, so a lower bound on full-vocabulary KL. All read the same reference cache. `t8x` is oQ4h-hc8 with only its n-gram table replaced by an 8-bit one (byte-checked); `t8` is a rebuild with an 8-bit table (`../ple-table-precision.md`). |

Summary rows carry Wilson 95% intervals. Per-sample rows hold scores only, not completions.
The `prose` category is generated word sequences, so its top-1 agreement says little.

## raw/

| file | rows | what |
|---|---|---|
| `ple-oq3.5h-hc8.jsonl` | 36 | `harness.run` with `../config/03-ple-offload-grid.yaml` on oQ3.5h-hc8: `qwen4_ple_ssd_offload` off (`resident/*`) vs on (`ssd/*`), 1K/8K/32K prompts, cold and warm, 3 rounds with the arms alternating each round. TTFT and decode come from server timing; `peak_rss_gb` is the server process's RSS sampled every 250 ms (a lower bound on the peak). |
| `ple-oq4h-hc8.jsonl` | 36 | The same `../config/03-ple-offload-grid.yaml` on oQ4h-hc8 (2026-12-05), for the card's offload claims (`../release/card-claims-audit.md`). In round 0, the three `resident/*/cold` rows sampled about 2 GB of RSS, far below every other resident row (about 32 GB); the cause is not identified. Medians over three rounds are unaffected; do not quote round-0 RSS. |
| `mtp-oq3.5h-hc8.jsonl` | 60 | `../config/02-mtp-grid.yaml` on oQ3.5h-hc8: MTP off, adaptive (max depth 3), fixed depth 1/2/3; code and prose prompts at 1K/8K; 256 output tokens, warm cache, c1; 3 rounds with every arm once per round. Acceptance comes from the server's MTP log line (`mtp.*`). Two earlier attempts were discarded and are not here: one read the wrong server log (no acceptance), and one ran the adaptive arm with a fixed depth left set by the previous arm. |
| `mtp-oq4h-hc8.jsonl` | 60 | The same grid on oQ4h-hc8, its own session (2026-12-05). Acceptance from the server MTP log; every row has `reasoning_tokens` 0. |
| `fusion-control/fusion-*.jsonl` | 9 each, 4 files | `decode-fusion-control.md`: `config/04-model-pair-grid.yaml` on oQ4e and oQ4h-hc8, each in a stock server process and in one with oMLX's routed-decode patch disabled by `scripts/no-routed-decode/sitecustomize.py`; three rounds, server mode order alternating (`scripts/fusion-control.sh`). The off arm is marked by `-routed-decode-off` in `model_revision` and the file name. |
| `oqh-fusion-fix/oqhfix-*.jsonl` | 9 each, 4 files | `oqh-fusion-fix.md`: `config/04-model-pair-grid.yaml` on oQ4e and oQ4h-hc8, each on the stock oMLX build and on the fork commit `fc488a1d` (fused routed decode for grouped oQh); three rounds, build order alternating (`scripts/oqh-fusion-pair.sh`). The patched arm is marked by `-oqh-fused` in `model_revision` and the file name, and by `server_git_sha`. A first attempt, aborted after one stock round when the patched build failed to start, is not here. |
| `oqh-fusion-fix-mtp1/mtp1-*.jsonl` | 12 each, 4 files | `oqh-fusion-fix.md`, follow-up: `config/05-mtp1-build-pair.yaml` (the fixed-depth-1 cells of the MTP grid) on oQ4e and oQ4h-hc8, stock build and fork commit `fc488a1d`; three rounds, build order alternating (`scripts/oqh-fusion-pair.sh` with `CFG`/`TAG`). Acceptance from the server MTP log. In round 0 the stock arms, which ran first, show higher acceptance and in several cells faster decode than every later round; the cause is not identified, and the medians set it aside. |
| `oqh-fusion-fix-window/window-*.jsonl` | 12 each, 4 files | `oqh-fusion-fix.md`, follow-up 2: `config/05-mtp1-build-pair.yaml` on oQ4e and oQ4h-hc8, stock build and fork commit `6aabc25e` (adds a fused verify window for grouped oQh); three rounds, build order alternating (`scripts/oqh-fusion-pair.sh` with `CFG`/`TAG`/`SUFFIX`). The patched arm is marked `-oqh-window`. |
| `oqh-fusion-fix-head/pr5998-*.jsonl`, `pr5998-mtp1-*.jsonl` | 9 each (4 files, MTP off) and 12 each (4 files, MTP depth 1), 84 in all | `oqh-fusion-fix.md`, head-commit entry: `config/04-model-pair-grid.yaml` and `config/05-mtp1-build-pair.yaml` on oQ4e and oQ4h-hc8, stock oMLX main `020e17c5` vs the pull request head `ffee47d2` (`scripts/oqh-fusion-pair.sh` with `CFG`/`TAG`/`SUFFIX`); three rounds, build order alternating. The patched arm is marked `-pr5998` in the file name and `model_revision`, and by `server_git_sha`. Aggregation: median of the three rounds per cell. Evidence level: Measured. One oQ4e stock row (8K, MTP off, round 2) ran at 64.0 tok/s against 106.3 and 105.6 in the other rounds; the cause is not identified, the median sets it aside and the row is kept. |
| `oqh-shared-fold/sf04-*.jsonl`, `sf05-*.jsonl` | 9 each (6 files, MTP off) and 12 each (6 files, MTP depth 1), 126 in all | `oqh-residual-gap.md`, shared-expert fold result: `config/04-model-pair-grid.yaml` and `config/05-mtp1-build-pair.yaml` on oQ4e and oQ4h-hc8, three oMLX builds: stock `020e17c5`, `ffee47d2` (#5998) and `ef61171b` (folds the affine shared expert into the oQh launches); three rounds, build order rotated. The build is the file-name suffix (`-pr5998`, `-shared-fold`, none for stock), `model_revision` and `server_git_sha`. Aggregation: median of the three rounds per cell; acceptance from `mtp.accepted` / `mtp.drafted`; decode time per MTP cycle is `decode_s / mtp.cycles`. Evidence level: Measured. In the code-at-8K cells round 0 of the stock and fold arms shows higher acceptance than rounds 1 and 2; the cause is not identified. |
| `memcap/memcap-<cap>gb-<model>.jsonl` | 6, 3, 6 | `release/card-claims-audit.md`: `config/06-memory-cap.yaml` with oMLX's memory guard pinned at 21 GB and 32 GB (`OMLX_MEMORY_GUARD_GB`; the server log shows the pinned ceiling at each start), oMLX 46a31ded, one 64 GB machine, cells run back to back. At 21 GB, oQ4h-hc8 has no rows: every request got 507 (model does not fit under the ceiling). At 21 GB, repeat 2 of oQ3.5h `ssd/32k/cold` has null output: the memory enforcer aborted it at the hard watermark (Observed in the server log). At 21 GB for oQ3.5h and at 32 GB for oQ4h, the `resident` cells were moved to SSD by oMLX at load ("PLE forced to SSD"), so they are second SSD runs, not resident ones. At 32 GB, oQ3.5h `resident/32k/cold` has no rows: the prefill guard rejected it with 400. |
| `hc-floor-pair/pair-*.jsonl` | 9 each, 2 files | For jundot/omlx#6000 (HC precision floor): `scripts/model-pair.sh` with `../config/04-model-pair-grid.yaml`, oQ3.5e vs oQ3.5e-hc8 on oMLX 46a31ded, three rounds alternating model order, MTP off (the exact hybrid projection path the log counts is not installed with MTP on; the fused HC kernels themselves are not gated on MTP, read from code in `decode-path-map.md`). The server logged 42 exact hybrid projection pairs for oQ3.5e and 80 for oQ3.5e-hc8 at every load (Observed). |
| `hc-floor-mtp1/pair-*.jsonl` | 6 each, 2 files | For jundot/omlx#6000, MTP on: `scripts/model-pair.sh` with `../config/13-hc-floor-mtp1.yaml` (`mtp_fixed_depth: 1`, 1K and 8K code prompts, cold, 256 output tokens, thinking off, offload off), oQ3.5e vs oQ3.5e-hc8 on oMLX 46a31ded, three rounds, model order alternating, predeclared in `../hc-floor-mtp.md`. The server ran with the dispatch probe (`../scripts/hc-fused-probe`) on `PYTHONPATH`; its cumulative counts went to the server log, not to these records; `hc-floor-mtp1/dispatch-probe.json` holds the per-build totals differenced from it (numbers only). Acceptance from the server MTP log. Aggregation: median decode tok/s over three rounds per cell; acceptance pooled as sum accepted over sum drafted. Round 0 shows no anomaly in either arm, and excluding it moves no verdict. Evidence: Measured (matched in time); the dispatch counts are Observed. |
| `pair-Qwen4-35B-A3B-oQ4e-mtp.jsonl`, `pair-Qwen4-35B-A3B-oQ3.5h-hc8-mtp.jsonl` | 9 each | `../config/04-model-pair-grid.yaml` via `../scripts/model-pair.sh`: oQ4e and oQ3.5h-hc8 on one server, 1K/8K/32K cold, MTP off, table resident, 3 rounds with the model order alternating (A B, B A, A B). |
| `pair-oq4h/pair-Qwen4-35B-A3B-oQ4e-mtp.jsonl`, `pair-oq4h/pair-Qwen4-35B-A3B-oQ4h-hc8-mtp.jsonl` | 9 each | The same pair grid, oQ4e against oQ4h-hc8, run as its own session. |

**RSS is not comparable across checkpoints.** In the pair files oQ4e, with its n-gram table resident (the server
logged `PLE mode ... resident`), sampled at 21.2 GB, below its 35.2 GB of weights; oQ3.5h-hc8 sampled at 30.1 GB.
`peak_rss_gb` counts mapped pages only once touched, and a few requests touch few of 256 experts, so a checkpoint
whose weights stay file-mapped looks smaller than one whose loader copies them (Inferred; not isolated). Within one
checkpoint, offload on vs off, it still shows the table moving out (Observed).

## profile/

| file | rows | what |
|---|---|---|
| `oq4e.json`, `oq3.5h-hc8.json`, `oq4h-hc8.json` | 1 each | `tools/qwen4_profile`, table resident, contexts 1K/8K, run back to back (not interleaved). Read `unprofiled_ms_per_step` for step time; the component shares carry a 5-6x sync overhead (`measured_overhead_ratio`) and rank only. |
| `expert-microbench.jsonl` | 12 | `../scripts/expert_microbench.py`: one layer's `switch_mlp` at the decode shape (1 token, 8 random experts per call, same seed across models), layers 0/1/2/20, 400 timed calls each, median and p10/p90 in microseconds, `mx.eval` inside the timer. |

Evidence levels: task scores and KL are **Measured** (same prompts and the same BF16 reference for every
arm; greedy, so not time-dependent); RSS is **Observed**; the ratios quoted in `../release/DECISION-first-release.md`
are **Derived**.
