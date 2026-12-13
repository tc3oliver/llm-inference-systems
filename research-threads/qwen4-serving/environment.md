# Environment

Facts recorded 2026-12-12. Machine paths, hostnames and internal build names are
deliberately absent (DATA_POLICY.md); each `env` record in `results/raw/*.jsonl` carries
the versions and effective settings of that run.

| | |
|---|---|
| Machine class | Apple M4 Max, 16 CPU cores (12 performance, 4 efficiency), 40 GPU cores, 64 GiB unified memory |
| OS | macOS 27.0 (build 26A428) |
| Runtime | oMLX 0.8.5: upstream `main` at `546aa681` plus jundot/omlx#5998 (open at the time of writing) |
| MLX | mlx 0.32.5 / mlx-metal 0.32.5, mlx-lm 0.32.3.dev8, mlx-vlm 0.8.1 |
| Model | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, revision `1818a053e7a73515b84be7661dd628c4db7e375f` (35.2 GB of weights) |
| MTP | enabled, fixed depth 2 (`mtp_fixed_depth: 2`, `mtp_adaptive_max_depth: null`) |
| PLE | table resident: `qwen4_ple_ssd_offload: false` |
| Thinking | off per request (`chat_template_kwargs.enable_thinking: false`), temperature 0 |
| Memory guard | custom ceiling 53 GB, prefill guard on, soft/hard thresholds 0.85/0.95 |
| KV cache | paged SSD cache on the internal disk, hot cache 8 GB write-through, 100 GB cap; wiped before each labelled run unless `BENCH_KEEP_CACHE=1` |
| Scheduler (as deployed) | `max_concurrent_requests: 1`; `chunked_prefill`, `prefill_priority: speed`, `concurrent_priority: balanced`, `decode_fairness` |
| Server under test | loopback only, own base directory, own throwaway API key, port 18000 |

Two arms matter for every concurrency number. "As deployed" is `max_concurrent_requests: 1`
(requests queue and run one at a time). The raised arm sets `scheduler.max_concurrent_requests`
through `BENCH_SET` (the label states the value). A number is only comparable to one with the
same value.

Host state that affects timing: the machine had about 16 of 17 GB of swap in use before the
first run (`sysctl vm.swapusage`), and other jobs share the GPU lock but not each other's
memory. Every run records `peak_swap_used_gb`, `peak_compressor_gb` and `min_free_pct`.
