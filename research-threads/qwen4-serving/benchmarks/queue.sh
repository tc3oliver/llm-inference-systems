#!/bin/zsh
# Wait in FIFO order for the GPU lock, then run bench-run.sh (blocks until done).
#   benchmarks/queue.sh <label> <scenario[:conc]>...
HERE=${0:A:h}
[ -f $HERE/local.env ] && source $HERE/local.env
: ${BENCH_GPU_JOB:?set BENCH_GPU_JOB in benchmarks/local.env}
exec ${GPU_FIFO:?set GPU_FIFO (the local GPU queue wrapper) in local.env} $HERE/bench-run.sh "$@"
