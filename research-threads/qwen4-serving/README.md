# Qwen4 multi-tenant serving on a 64 GB M4 Max

Opened 2026-12-12, closed 2026-12-13. **Result: [reports/final-report.md](reports/final-report.md).** Question: on one 64 GB M4 Max running oMLX, with the deployed
Qwen4-35B-A3B MLX quantization and MTP, how many concurrent agent, API and
long-context requests can be served within a latency SLO, and which runtime
changes raise that number without measurable quality loss?

Metrics, in priority order: SLO goodput and effective concurrency, aggregate
output tok/s, P95 TTFT/TPOT/E2E, unified-memory use, prefix-cache reuse, SSD I/O,
long-run stability. Single-request decode regression is bounded at 5%.

| file | contents |
|---|---|
| [reports/final-report.md](reports/final-report.md) | final result, gains per step, closed items |
| [progress.md](progress.md) | live state, next steps (read first after a restart) |
| [environment.md](environment.md) | hardware, software, model revision |
| [upstream-audit.md](upstream-audit.md) | upstream PR/issue state and reuse decisions |
| [roadmap.md](roadmap.md) | R01–R12 priority and status |
| [upstream-prs.md](upstream-prs.md) | PRs opened from this thread |

Runtime changes live in the oMLX fork, not here (repo `CLAUDE.md`).
GPU runs go one at a time through the GPU-job wrapper; see `progress.md`.
