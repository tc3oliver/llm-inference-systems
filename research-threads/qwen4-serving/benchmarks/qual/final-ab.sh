#!/bin/zsh
# Final matched P / N / B / I comparison (ABBA, 3 rounds): one fresh server per arm per round, same seed within a round.
# Gains are split in three: upstream version (P -> N), settings (N -> B), code (B -> I). Preflight fails the run when the
# arms differ in anything else (settings keys, model files, package versions, dirty tree).
#   P  production build, as deployed (max_concurrent_requests=1, hot cache 8GB)
#   N  base-next worktree (upstream 5872dbca + #5998) with P's settings: isolates the upstream version
#   B  N's tree + settings only: mc=8, hot cache cap 4GB; PLE resident, MTP depth 2 and chunk 2048 are already the defaults
#   F  (optional, ARMS="P B F I") B's settings on BENCH_WT_F, the base plus the single stale-decode-pads fix, for when B crashes
#   I  BENCH_WT_I (integration tree) with B's settings plus anything in BENCH_I_SET / BENCH_I_MODEL_SET
# Settings gain = B vs P; code gain = I vs B (or F). Each job is ~15-20 min; jobs go through the FIFO one at a time.
#   benchmarks/qual/final-ab.sh [name=qual] [rounds=3]
HERE=${0:A:h}; source $HERE/../local.env
name=${1:-qual}; rounds=${2:-3}; ARMS=(${=ARMS:-P N B I})
# short-4k sweep 1,2,4,8 gives effective concurrency at SLO and the c=1 single-request figures; checklist = correctness per arm
STEPS=(short-4k:1 short-4k:2 short-4k:4 short-4k:8 agent-tools sustained-mixed api-1k:4 ctx-32k:4 'mix-128k+3x8k' checklist)
BSET="scheduler.max_concurrent_requests=8 cache.hot_cache_max_size=4GB"
set -a; source $HERE/../local.env; set +a
EXPECT=${BENCH_EXPECT_I_SHA:+--expect-i-sha $BENCH_EXPECT_I_SHA}
${BENCH_PREFLIGHT_PY:-$BENCH_PROD_ROOT/current/.venv/bin/python} $HERE/preflight.py --arms $ARMS ${=EXPECT} > $BENCH_SCRATCH/preflight-$name.json \
  || { echo "preflight FAILED, see $BENCH_SCRATCH/preflight-$name.json" >&2; command grep -A8 '"fails"' $BENCH_SCRATCH/preflight-$name.json >&2; exit 1; }
cp $BENCH_SCRATCH/preflight-$name.json $HERE/../../results/raw/$name.preflight.json
wt() { echo "BENCH_OMLX_BIN=$1/.venv/bin/omlx BENCH_PYTHON=$1/.venv/bin/python BENCH_OMLX_SRC=$1"; }
for r in $(seq 1 $rounds); do
  order=($ARMS); [ $((r % 2)) = 0 ] && order=(${(Oa)ARMS})
  for arm in $order; do
    case $arm in
      P) e=(BENCH_SET=); ms= ;;
      N) e=($(wt $BENCH_WT_NEXT) BENCH_SET=); ms= ;;
      B) e=($(wt $BENCH_WT_NEXT) BENCH_SET="$BSET"); ms= ;;
      F) e=($(wt $BENCH_WT_F) BENCH_SET="$BSET"); ms= ;;
      I) [ -n "$BENCH_WT_I" ] || { echo "set BENCH_WT_I" >&2; exit 64; }
         e=($(wt $BENCH_WT_I) BENCH_SET="$BSET ${BENCH_I_SET:-}"); ms=${BENCH_I_MODEL_SET:-} ;;
    esac
    env $e BENCH_MODEL_SET="$ms" BENCH_SEED=$r $HERE/../queue.sh $name-$arm-r$r $STEPS
  done
done
