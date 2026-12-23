# Data

| file | rows | contents | level |
| --- | --- | --- | --- |
| `copy-replay.csv` | 32 | one row per tool format, MTP rate and variant: aggregate counts over one seeded sample (seed 4) | Derived (replay, no model run) |

`cost` is modeled: 1/0.55 for a cycle with a 16-row copy window, 1 otherwise.
`cycle_reduction_pct` and `cost_reduction_pct` are against `current` with the
same format and rate. The corpus is private and not reproducible from here.

## short-copy-pair.csv

4 rows, one per arm, in run order (`order`), 2026-12-23, M4 Max, one session. Sums over the server's per-request
MTP telemetry lines and the client records (`scripts/pair_client.py`), built by `scripts/aggregate.py pair`.
"MTP stage time" in the prose is `backbone_ms + mtp_ms + sample_ms + cache_ms`; `wall_s` is the sum
of request wall times. Evidence level: Measured (ABBA pair).

## production-traffic.csv

1 row, built by `scripts/aggregate.py traffic` from the production server's logs, `first` to `until`. Counts and
sums only. `long_*` is over 8,000 prompt tokens; `mtp_*` and `copy_*` sum the per-request MTP lines. Evidence
level: Observed (the runtime reported it). The logs are private and not reproducible from here.
