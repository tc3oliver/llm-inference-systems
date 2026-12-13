# Progress

## State (2026-12-12)

- Production server stopped for the research period, by the owner's go. At the end, the
  best qualified configuration is applied to production.
- Phase 0 (upstream audit), Phase 2 (benchmark framework, baseline) and source
  investigations for R01–R11 started in parallel.
- Benchmark harness and first baseline (task 93) done: `benchmarks/`, `results/raw/baseline-*.jsonl`; see "GPU runner" below.

## Next (strategy reset 2026-12-12, see roadmap.md)

- #106 baseline reconciliation (bench-b, GPU priority) -> #100 narrowed to the mc sweep -> B defined.
- #107 decode-batch per-op profile (prof-g), #108 scheduler timeline (sched-d),
  #109 capacity accounting incl. reopened KV quant/SSD/PLE (mem-e), #110 #6079/NVFP4 review (audit-a).
- `integration/m4-max-64gb` in the oMLX fork starts at exp/base-next (upstream 5872dbca + #5998);
  confirmed code changes are added as they land.
- Settled without new runs: base N ~= P; PLE resident; chunk 2048; hot cache 8 vs 4 no difference.

## GPU runner

Benchmarks live in `benchmarks/` (see its README). One command queues a run: it waits for the
GPU lock, starts a research oMLX on :18000 with its own base directory and throwaway API key,
runs scenarios, and stops the server. Production on :8000 is never touched.

    benchmarks/queue.sh <label> <scenario[:concurrency]>...
    # e.g.  benchmarks/queue.sh sched-d-pr1 short-4k:8 mix-128k+3x8k sustained-mixed

Results append to `results/raw/<label>.jsonl` (use a unique label per build/arm; the label is
also the base-dir name under the scratch area). Summarize with
`python benchmarks/summarize.py results/raw/<label>.jsonl`.

Measuring your own build of oMLX (a worktree venv, not production):

| env var | meaning |
|---|---|
| `BENCH_OMLX_BIN` | `omlx` binary of your venv (e.g. `<worktree>/.venv/bin/omlx`); `BENCH_PYTHON` for its python if it lacks httpx/yaml |
| `BENCH_OMLX_SRC` | git worktree of that build; its sha and `log -1` go in the `env` record (otherwise the production sha is recorded) |
| `BENCH_RELEASE_DIR` | release dir supplying `state/` settings and the env-record sha (default: production `current`) |
| `BENCH_SET` | settings.json overrides, space separated: `scheduler.max_concurrent_requests=8` |
| `BENCH_MODEL_SET` | per-model overrides: `mtp_fixed_depth=2 specprefill_enabled=false` |
| `BENCH_MODEL_PATH` | alternate model directory |
| `BENCH_KEEP_CACHE=1` | keep the SSD prefix cache of an earlier run with the same label |

    BENCH_OMLX_BIN=$WT/.venv/bin/omlx BENCH_SET="scheduler.max_concurrent_requests=8" \
      benchmarks/queue.sh qsa-c-on short-4k:8 mix-64k+7x16k

Rules: queue.sh polls every 20 s while another job holds the lock and runs to completion once it
has it, so start it in the background and expect to wait. Always run the baseline arm with the
same `BENCH_SET` and scenarios as the arm under test, back to back, so the pair is matched in
time. `scheduler.max_concurrent_requests` is 1 as deployed: set it explicitly or concurrency
numbers describe a server that serializes requests. Keep one server per label; do not reuse :18000
by hand while a queued job may start.

## Early-stop rule (from 2026-12-12)

Read results after every GPU job, before queuing the next.
1. An arm that crashes, errors, or loses more than 10% on the primary metric in round 1, by more
   than the observed round-to-round spread, is dropped with the reason recorded.
2. Two rounds within noise: stop and record "no difference established".
3. A third round only when rounds 1 and 2 disagree or the gap decides the production config.

## Early-stop rule amendment (owner, 2026-12-12)

Before dropping a code change that shows no end-to-end gain, confirm it runs on the intended
path and is not masked by another bottleneck. Memory, prefill peak, P95 and KV-move gains count.

## Final qualification kit

`benchmarks/qual/` (README there): `final-ab.sh` (P/B/I ABBA), `stability.sh` (2 h, abort on engine error), `qualify.sh` (API/tool/MTP/prefix/determinism/image checklist). Prepared, dry-run only; the lead triggers the full runs.
