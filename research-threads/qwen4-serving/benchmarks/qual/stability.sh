#!/bin/zsh
# 2-hour stability run of one build at :18000: mixed sustained load (stability-mixed, 4 workers), samples every 30 s
# (footprint, swap counters, pressure level, compressor, free %), aborts gracefully on any engine error in the server log.
# Env as in bench-run.sh (BENCH_OMLX_BIN/PYTHON/SRC, BENCH_SET, BENCH_MODEL_SET). BENCH_STAB_S=<seconds> shortens it.
#   benchmarks/qual/stability.sh <label>      result: results/raw/<label>.jsonl (request, sample, summary with 10-min timeline, abort)
HERE=${0:A:h}
exec $HERE/../queue.sh ${1:?label} stability
