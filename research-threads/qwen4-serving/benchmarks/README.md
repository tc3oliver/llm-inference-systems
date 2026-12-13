# Serving benchmarks

Multi-tenant streaming load generator for one oMLX server. Queue instructions for teammates are in
`../progress.md` ("GPU runner"); the machine and software are in `../environment.md`.

| file | role |
|---|---|
| `scenarios.yaml` | workload definitions: classes, context sizes, shared prefixes, agent sessions, arrival patterns |
| `loadgen.py` | async streaming client + resource sampler; one scenario per call; appends JSONL |
| `bench-run.sh` | start research server (:18000), run steps, stop it; run under `gpu-job.sh` |
| `queue.sh` | retry `gpu-job.sh` while the GPU lock is busy, then run `bench-run.sh` |
| `mc_final.sh` | concurrency 2 / 4 / 8 on the release build, interleaved rounds |
| `mc_table.py` | tables from `mcf-*` runs, by scenario and by request class |
| `omlx_mlxmem.py` | `omlx serve` plus a thread recording MLX memory (`BENCH_MLXMEM=1`) |
| `prep_base.py` | build the research base dir: production settings with credentials blanked, test key, model symlink |
| `summarize.py` | table of summaries; effective concurrency of sweeps |

Reuses `harness/client.py` (request body, usage parsing), `harness/mtp_log.py` (acceptance lines),
`harness/server.py` (vm_stat, memory_pressure) and `workloads/generator.py` (seeded prompts).

## Record types (one JSONL file per label)

- `env`: macOS, package versions, source sha, model revision, effective scheduler/memory/model settings. No credentials.
- `request`: per request. `ttft_s` (first content or reasoning delta), `tpot_s` ((last-first)/(output_tokens-1)),
  `e2e_s`, `queue_s` (client TTFT minus the server's own TTFT; the server clock starts at admission),
  `prompt_tokens`/`cached_tokens`/`output_tokens` from server usage, `slo_met`, `status`, `error`. Unmeasured is `null`.
- `sample`: every `--sample-every` s: `footprint_gb` (`footprint` of the server pid, phys footprint), `swap_used_gb`,
  `compressor_gb`, `wired_gb`, `free_pct` (`memory_pressure`), `ssd_cache_gb` (`du` of the SSD cache dir).
- `summary`: per run. Per-class P50/P95/P99 of TTFT/TPOT/E2E/queue, `aggregate_output_tok_s` (output tokens over run
  wall time, including prefill), `goodput_tok_s` (only SLO-meeting requests), `slo_attainment`, peaks, and
  `mtp_log` acceptance pooled over every sequence finished in the run (per-request attribution is not possible: the log
  line carries no request id, and usage carries no `mtp_` keys on this build).

## Definitions and limits

- SLO per request: `ttft <= ttft_base_s + uncached_prompt_tokens / prefill_tok_s` and `tpot <= tpot_s`, defaults
  3 s, 1000 tok/s, 0.15 s (scenario `slo:` or a group's `slo:` overrides). The defaults are a choice, not a measurement.
- Effective concurrency (`summarize.py`): largest swept level whose attainment is at least 0.95, with every smaller level also passing.
- Prompt sizes: the Qwen4 tokenizer cannot be loaded here, so the generator counts approximately. `loadgen.py` sends one
  `max_tokens=1` request first and rescales all targets by the server's prompt token count (`token_scale` in the summary),
  so `prompt_tokens` is within a few percent of the target but not exact. The calibration request is not recorded.
- Prompts are synthetic prose from `workloads/generator.py`, never written to disk. Seeds differ per run id, so scenarios in
  one server session do not hit each other's prefix cache except through the intended shared prefix or agent turns.
- Client runs in the same machine as the server; its CPU use is small but not zero.
- Scenario `short-4k` and `api-1k` take `--concurrency` (or `scenario:N` in `bench-run.sh`) as the number of simultaneous requests;
  `sustained-*` uses it as the worker count.

## Direct use

    python loadgen.py --scenario smoke-4k --out /tmp/x.jsonl --url http://127.0.0.1:18000 \
        --model-dir <model dir> --api-key-file <file> --pid <server pid> --ssd-dir <cache dir> --server-log <server.log>

## Scenario notes

- `uniq-16k`: four concurrent 16K-token prompts with no shared head. The in-flight-prefix code is reachable (prompts of at least 8192 tokens) but has no donor to match, so the scenario shows the cost of that code on traffic it cannot help. Used in the `fin*` runs next to `agent-tools`, where it can.
