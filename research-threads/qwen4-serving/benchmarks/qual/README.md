# Final qualification kit

Trigger order (the lead starts each; none runs by itself). All runs use :18000 with a throwaway base directory; nothing
touches :8000. Machine paths live in the untracked `benchmarks/local.env` (`BENCH_WT_I` is the integration tree).

| script | what | cost |
|---|---|---|
| `final-ab.sh [name] [rounds]` | matched ABBA P / N / B / I (optional F). Runs `preflight.py` first (fails on any unintended difference between arms). Steps: short-4k:{1,2,4,8}, agent-tools, sustained-mixed, api-1k:4, ctx-32k:4, mix-128k+3x8k, checklist; 3 rounds, one fresh server per arm per round | 12 jobs of about 18-25 min |
| `preflight.py --arms P N B I [--expect-i-sha SHA]` | no GPU: builds each arm's settings in a throwaway dir and compares them, model file hashes, package versions, source shas, a clean I tree | seconds |
| `stability.sh <label>` | 2 h mixed sustained load on one build; samples every 30 s; aborts on any engine error | one 2 h job |
| `qualify.sh <label>` | checklist: OpenAI and Anthropic APIs (plain and streaming), tool calling both ways, MTP active (acceptance line in the log), prefix-cache hit on a repeated prompt, temperature-0 determinism, image input | about 3 min |

- **Arms.** P is production as deployed (`max_concurrent_requests=1`, hot cache 8GB). N is the base-next tree (upstream `5872dbca` + #5998) with P's settings, so P -> N is the upstream version alone. B is N's tree with settings only:
  `scheduler.max_concurrent_requests=8`, `cache.hot_cache_max_size=4GB`; PLE resident, MTP fixed depth 2 and the 2048
  prefill chunk are the existing defaults. I is `BENCH_WT_I` with B's settings plus `BENCH_I_SET` / `BENCH_I_MODEL_SET`.
  If B crashes at high concurrency, add F (`ARMS="P B F I"`, `BENCH_WT_F`: B plus the stale-decode-pads fix) and report
  the crash as a B stability failure.
- **Reading.** Three separate gains: upstream version (P -> N), settings (N -> B), code (B -> I, or F -> I). `ab_table.py` prints them with a `noise` mark when the arms' ranges overlap, plus effective concurrency per arm from the short-4k sweep, c=1 rows, goodput, P95 TTFT/TPOT per class, and the checklist result per arm round.
- **Hot cache.** `hot cache used/cap` in the table is the measured use (admin stats endpoint, sampled every few seconds) against the configured cap; the cap change 8 -> 4 GB is not a footprint change, so compare it with `peak foot GB`. `python benchmarks/ab_table.py 'results/raw/qual-*.jsonl'`
  gives median [min-max] over rounds per step and arm, failed requests, and swap-affected rounds. A gap smaller than
  the round range is not a difference (n=3).
- **Stability result.** The summary carries `timeline` (10-minute windows: requests, failures, SLO met, TTFT p95),
  peaks of footprint, swap, compressor and `max_pressure_level`, swap-in/out rates, and `stopped_early`. An `abort`
  record names why the watcher stopped it (engine error in the server log, or the server process died); the process
  exit status is then 3. `python benchmarks/qual/stability_verdict.py results/raw/<label>.jsonl` applies the lead's criteria (0 aborts, 0 failed requests, footprint slope over the last 60 min under 0.5 GB/h, median swap-in under 20 MB/s; exit 0 pass, 1 fail, 2 too short to judge).
- **Checklist exit.** `results/raw/<label>.checklist.jsonl` has one line per check plus a summary line.
  `qualify_checks.py --allow-production` exists for the post-go-live check against the production port and is for
  the lead only; the other scripts refuse :8000.
- **Dry run before the 2 h run:** `BENCH_STAB_S=90 benchmarks/queue.sh <label> checklist stability`.

- **Attach mode (built release):** `BENCH_ATTACH_BASE=<release>/state BENCH_RELEASE_DIR=<release> BENCH_OMLX_SRC=<its source tree> BENCH_SET=... benchmarks/qual/stability.sh <label>` (same for `qualify.sh`) tests the server already listening on :18000 instead of starting a worktree build. The api key is copied from its `settings.json` into a mode-600 temp file and removed on exit; the server is not stopped. The env record carries `attached: true`; `BENCH_SET` is only recorded, not applied.
