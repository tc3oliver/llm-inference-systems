#!/bin/zsh
# Matched A/B across oMLX builds, one queued job (one fresh server) per arm per round, order reversed on
# alternate rounds (P N R, R N P, P N R, ...). Every arm of a round uses the same seed and prompts.
#   benchmarks/ab.sh <name> <rounds> "<BENCH_SET>" <step>...
# Arms: P = production build, N = $BENCH_WT_NEXT, R = $BENCH_WT_ROLLBACK (worktrees with .venv, from local.env).
HERE=${0:A:h}; source $HERE/local.env
name=$1; rounds=$2; sets=$3; shift 3
for r in $(seq 1 $rounds); do
  order=(P N R); [ $((r % 2)) = 0 ] && order=(R N P)
  for arm in $order; do
    case $arm in
      P) env=() ;;
      N) env=(BENCH_OMLX_BIN=$BENCH_WT_NEXT/.venv/bin/omlx BENCH_PYTHON=$BENCH_WT_NEXT/.venv/bin/python BENCH_OMLX_SRC=$BENCH_WT_NEXT) ;;
      R) env=(BENCH_OMLX_BIN=$BENCH_WT_ROLLBACK/.venv/bin/omlx BENCH_PYTHON=$BENCH_WT_ROLLBACK/.venv/bin/python BENCH_OMLX_SRC=$BENCH_WT_ROLLBACK) ;;
    esac
    env BENCH_SEED=$r BENCH_SET="$sets" $env $HERE/queue.sh $name-$arm-r$r "$@"
  done
done
