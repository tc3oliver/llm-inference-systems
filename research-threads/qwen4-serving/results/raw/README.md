# Raw benchmark records

JSON lines written by `benchmarks/loadgen.py` through `benchmarks/bench-run.sh` (record types in
`benchmarks/README.md`). Nothing is smoothed or back-generated; an unmeasured field is `null`.
No prompt or completion text is stored. One file per label; teammates' labels land here too and
carry their own provenance in their `env` record.

| file | `env` | `request` | `sample` | `summary` | what |
|---|---|---|---|---|---|
| `baseline-mc1.jsonl` | 1 | 120 | 244 | 11 | as deployed: `scheduler.max_concurrent_requests=1`; 4K sweep c=1..16, mixes, agent, Poisson, burst, sustained |
| `baseline-mc8-sweep.jsonl` | 1 | 63 | 82 | 6 | `max_concurrent_requests=8`; 4K sweep c=1,2,4,8,16,32 |
| `ab-mc8-{P,N,R}-r{1,2,3}.jsonl` | 9 | 378 | 1039 | 72 | matched A/B (production base, base-next, base-next-rollback), `max_concurrent_requests=8`, 8 steps per round; `reports/optimized-baseline.md` |
| `mcsweepN-mc{1,2,4,8}-o{1..5}.jsonl` | 5 | 303 | 401 | 10 | `max_concurrent_requests` sweep on base-next, order 1 2 4 8 1 |
| `mtpab-{M,F}-r{1,2}.jsonl` | 4 | 276 | 363 | 16 | MTP on (M) / off (F) on base-next, mc=8, order M F F M |
| `baseline-mc8.jsonl` | 1 | 87 | 205 | 6 | `max_concurrent_requests=8`; mixes, agent, Poisson, burst, sustained. The 4K sweep steps of this label failed to launch (a shell bug, fixed) and are not in the file; the sweep is in `baseline-mc8-sweep.jsonl` |

`pads-check-cost.txt` (added 2026-12-13) is not a loadgen record: it is the console output of the three scripts in
`scripts/pads-check/`, on random-weight models, for the cost of the stale-pads check in jundot/omlx#6376. See
`experiments/rollback-keyerror.md`. The scripts run from an oMLX checkout with its test directory on `PYTHONPATH`.

Counts were taken from the files on 2026-12-12.

Provenance: oMLX 0.8.5 (upstream `546aa681` + jundot/omlx#5998), `Qwen4-35B-A3B-oQ4e-mtp` at revision
`1818a053e7a73515b84be7661dd628c4db7e375f`, MTP fixed depth 2, thinking off, temperature 0; see
`../../environment.md`. Each file's `env` record holds the effective settings. Each label ran on a fresh
server with an empty SSD prefix cache, after one discarded warmup request and one discarded
`max_tokens=1` calibration request per scenario.

Evidence level (EVIDENCE.md): Observed (client timings, server usage, `footprint`, `vm_stat`) for single
values. Nothing here is a matched pair yet: each scenario ran once per label (n=1 run, seed 1), and the
`mc1` and `mc8` arms were run at different times with other jobs using the GPU lock between them, so
differences between them are not Measured.

Known limits that affect reading:
- Each run is a single repetition; P95/P99 of small groups (n<20) are interpolations of few points.
- Host swap was 16-27 GB in use throughout (it was ~16 GB before the first run); runs were not isolated from that.
- `mtp_log.accept_rate` is pooled over every sequence the server finished during the run, including the
  discarded calibration request when it falls in the window, not per request.
- `aggregate_output_tok_s` divides output tokens by the run's wall time, which includes prefill and queueing.
  For 4K-prompt scenarios it is prefill-bound and says little about decode capacity.
- The client shares the machine with the server.

One post-hoc edit: the absolute path in `env.model_settings.specprefill_draft_model` (an unused setting,
SpecPrefill is off) was reduced to its directory name in the three baseline files, for DATA_POLICY.md.
`bench-run.sh` now does this for new records.

Later files (`ab-*`, `mcsweepN-*`, `mtpab-*`) were written by `loadgen.py` revisions that add (a) `status: incomplete` for a
stream that ends without usage (introduced after `ab-mc8-R-r1` and `ab-mc8-P-r1`/`N-r1`/`R-r1` were written, so
a truncated stream there is recorded `ok` with null `output_tokens`; the server log shows the error) and (b) cumulative
`swapins_gb`/`swapouts_gb` in `sample` records (absent before `mcsweepN-*`; `ab-mc8-*` has swap use only). Also present in
`results/raw/` are files written by other teammates' jobs, which carry their own `env` record. `env.omlx_src_sha`/`omlx_src_head`
identify the build of each arm.

`qualdry*`: dry runs of the qualification kit (`benchmarks/qual/`) on the production build, mc=8: `qualdry.jsonl` is a 90 s
`stability` step (14 requests, 0 failed); `qualdry.checklist.jsonl` is the first checklist run (10 of 11 passed; the failing
`anthropic_stream` check was too strict about a leading `ping` event and was corrected); `qualdry2.checklist.jsonl` is the
corrected run (11 of 11). They are tooling checks, not results.

## Final comparison, stability and qualification (`qual-*`)

Written by `benchmarks/qual/final-ab.sh` (three ABBA rounds, arms P production as deployed, N upstream version with P's
settings, B N's tree with mc 8 and a 4 GB hot cache, I the integration tree 7850ee55 with B's settings), `stability.sh` and
`qualify.sh`. `qual.preflight.json` (44 lines) is the preflight record that the four arms differ only in the intended
settings and tree, with the same model files, workloads and seed. Round `r<k>` of arm `<A>` is `qual-<A>-r<k>.jsonl`;
each has one `env` record, then request, sample and summary records per step (short-4k:1,2,4,8, agent-tools,
sustained-mixed, api-1k:4, ctx-32k:4, mix-128k+3x8k), and a `qual-<A>-r<k>.checklist.jsonl` (11 checks plus a summary
line, 12 lines). Evidence level: Measured for the P/N/B/I pairs (matched in time by the ABBA order); `ab_table.py` and
`final_report.py` aggregate them.

| Files | Rows | Content |
|---|---|---|
| `qual-P-r{1,2,3}.jsonl` | 276, 275, 276 | production as deployed |
| `qual-N-r{1,2,3}.jsonl` | 277, 275, 273 | upstream version, P's settings |
| `qual-B-r{1,2,3}.jsonl` | 272, 276, 277 | N's tree, mc 8, hot cache 4 GB |
| `qual-I-r{1,2,3}.jsonl` | 269, 271, 270 | tree 7850ee55, B's settings |
| `qual-*-r*.checklist.jsonl` | 12 each (12 files) | correctness checklist per round |
| `qual-I-stability.jsonl` | 1467 | 2 h `stability-mixed` on I (1225 requests, 0 failed, no abort); verdict from `stability_verdict.py` passed |
| `qual-I-check.jsonl`, `qual-I-check.checklist.jsonl` | 1, 12 | checklist on I after the stability run (env record only, then 11 of 11) |
| `qual-prod-attach.jsonl`, `qual-prod-attach.checklist.jsonl` | 1, 12 | checklist (11 of 11) against the production build of 7850ee55, attached on the research port (`BENCH_ATTACH_BASE`) |
| `qual-prod-smoke.jsonl` | 21 | 90 s stability smoke test on the same attached build (15 requests, 0 failed); too short for the footprint-slope criterion |
| `qual.preflight.json` | 44 | preflight record |

Notes: the first `qual-prod-*` files were written under a different label and renamed afterwards, with the label and
run id inside the records rewritten to match (DATA_POLICY: no internal release names). A first `final-ab` launch failed
its preflight (an argument-quoting bug in `final-ab.sh`, fixed); a stability job that started by mistake was stopped
and its output deleted. Nothing from it is in these files.

## Scheduler and prefix-cache candidate runs (`fin-*`, `fin2-*`, `s3*`, `ifp-*`, `eqc`, `eqs`)

Written by teammates' jobs through `loadgen.py` (mc 4, research port), each with its own `env` record that names the
build (`omlx_src_sha`/`omlx_src_head`). `-p<k>` is the queue slot of the run. The `label` inside an `env` record can differ from the file name (`fin-*-V1-*` records `X`,
`fin-*-Ya-*` records `Y`); the file name is the one to cite. `at` files run `agent-tools` (24 requests), `uq` files run `uniq-16k` (4 requests). Rows are all records of the file.

| Files | Rows | Build (head) | Scenario |
|---|---|---|---|
| `fin-at-V1-p{1,4}` | 51, 50 | c1349cb6, merge of the stale-pads fix into the integration branch | agent-tools |
| `fin-at-Ya-p{2,3}` | 49, 49 | 7850ee55 | agent-tools |
| `fin-uq-V1-p{1,4}`, `fin-uq-Ya-p{2,3}` | 20 each | c1349cb6, 7850ee55 | uniq-16k |
| `fin2-at-Y-p{2,3}` | 49, 50 | 7850ee55 | agent-tools |
| `fin2-at-Z-p{1,4}` | 54, 57 | ff3b358a, the same tree with the in-flight-prefix merge reverted | agent-tools |
| `fin2-uq-Y-p{2,3}`, `fin2-uq-Z-p{1,4}` | 20 each | 7850ee55, ff3b358a | uniq-16k |
| `s3-B-p{1,6,7,9,11}` | 20 each | 62baa21a, tests commit of the stale-pads branch | short-4k:8 |
| `s3-P-p{2,5}` | 20 each | cb05aa28, queued-request promotion fix | short-4k:8 |
| `s3-S-p{3,4,8,10,12}` | 20 each | e784120c, wait for an in-flight prefill | short-4k:8 |
| `s3a-S-p1` | 49 | e784120c | agent-tools |
| `ifp-C-p{1,4}` | 53, 54 | cb05aa28 | agent-tools |
| `ifp-T-p{3,5}` | 50, 50 | a266f97c, wait for a donor prefill | agent-tools |
| `ifp-T1-p2` | 52 | 99468580, in-flight prefill wait | agent-tools |
| `eqc.jsonl`, `eqs.jsonl` | 2 each | 94e35fa2 | two env records each and no load records |

Evidence level: pairs are matched only where the arms' slots ran back to back (the slot numbers alternate between arms); the `fin2-*` pairs (Y against Z) are the matched before/after for the in-flight-prefix change on its latest commit.
The older `fin-*`, `s3*` and `ifp-*` runs are kept as the record of earlier candidates, not as the final comparison.

## MTP adaptation and decode micro-benchmarks (`mtp-adapt-*`, `decode-*`)

`mtp-adapt-{A,C,O}.jsonl` (146, 145, 146 rows): `loadgen.py` runs of `agent-shared` and `sustained-mixed` at mc 8.
A is build 3e029914 (parks MTP in a batch when a fixed chain depth stops paying), C is the research base 10917e83,
O is the same base with `mtp_enabled=false`. One run per arm.

`decode-*.jsonl` come from the decode micro-benchmark, not from `loadgen.py`, so they have no `env`, `request` or `summary`
records: one JSON row per cell with `mode`, batch `B`, context `ctx`, MTP `depth`, tokens, calls, seconds, `agg_tok_s`,
`tpot_ms`, `tok_per_call`, `prefill_s` and memory fields. Rows: `decode-abl-4k` 17, `decode-plain-4k` 12,
`decode-plain-32k` 6, `decode-poc-4k` 3, `decode-poc-32k` 2, `decode-stage-4k` 6, `decode-union-4k` 1.
`decode-greedy-{base,fix,off}.json` are single JSON documents (depth 2, B 4, context 32768) holding the generated token
ids and scheduler events of three greedy runs, for comparing outputs. Single repetitions: Observed, not a matched pair.

## Choosing the concurrency limit (`mcf-*`)

`mcf-mc{2,4,8}-r{1,2,3}.jsonl`: `benchmarks/mc_final.sh` on the release build (`7850ee55`), only
`scheduler.max_concurrent_requests` changed; round order 4 8 2, 2 4 8, 8 2 4; seed = round number; a fresh server with an
empty SSD cache per file. Steps: `sustained-mixed:8`, `agent-shared`, `ctx-32k:8`, `mix-64k+7x16k`. Each file has 1
`env` and 4 `summary` records; `request` / `sample` rows: mc2 81/179 (all 3 rounds); mc4 79/176, 79/176, 80/178; mc8
80/176, 81/178, 81/177.

These summaries add `activity` (admin activity view polled every 0.5 s: requests prefilling plus generating, time seen
waiting, guard level), `guard_events` (counts of memory-guard lines in the server log) and `mlx_memory` (MLX active and
cache bytes once a second). The last comes from `benchmarks/omlx_mlxmem.py`, which starts the unmodified server with a
recording thread; `omlx_bin_is_default` in the `env` record does not show that. A request never seen waiting is counted
as 0 s of queue wait, so waits under 0.5 s are not resolved.
