#!/bin/zsh
# One arm of the quantization A/B: serving steps (qwen4-serving bench-run.sh), then, on a fresh server with the
# same settings, the quality evals and the agent tasks. Run it under the GPU job wrapper.
#   arm.sh <label> <model-dir> <round> [evals, comma list or ""] [agent repeats]
# BENCH_OMLX_BIN / BENCH_PYTHON / BENCH_OMLX_SRC select another oMLX build (settings still come from production).
# Machine layout: qwen4-serving/benchmarks/local.env (untracked), plus QS_WORKTASK (agent task driver:
# <label> <task> <base-url> <model> <keyfile> <server-log>) set there or in the environment.
set -u
HERE=${0:A:h}; B=$HERE/../../qwen4-serving/benchmarks; set -a; source $B/local.env; set +a
LABEL=$1; export BENCH_MODEL_PATH=$2; R=$3; EVALS=${4-tools,gsm8k,humaneval,tools_long}; REPS=${5-3}
export BENCH_SEED=$R
mkdir -p $BENCH_SCRATCH
STEPS=(${=QS_STEPS:-short-4k:1 poisson-8k qsa-16k:1 qsa-32k:1 short-4k:4 short-4k:8 agent-tools sustained-mixed:8 ctx-32k:4 mix-64k+7x16k checklist})
$B/bench-run.sh $LABEL $STEPS; echo "[$LABEL] serving rc=$?"

REL=$BENCH_PROD_ROOT/$(/usr/bin/readlink $BENCH_PROD_ROOT/current); PY=$REL/.venv/bin/python
BASE=$BENCH_SCRATCH/base-$LABEL-q; PORT=18000; MODEL=${BENCH_MODEL_PATH:t}
MSETS=(); for kv in ${=BENCH_MODEL_SET:-}; do MSETS+=(--model-set $kv); done
$PY $B/prep_base.py $BASE --release-dir $REL --model-path $BENCH_MODEL_PATH --port $PORT $MSETS || exit 1
OMLX_BASE_PATH=$BASE ${BENCH_OMLX_BIN:-$REL/.venv/bin/omlx} serve --port $PORT > $BASE/logs/stdout.log 2>&1 & pid=$!
trap '/bin/kill $pid 2>/dev/null; wait $pid 2>/dev/null; /bin/rm -rf $BASE/ssd-cache' EXIT INT TERM
for i in {1..300}; do
  [ "$(/usr/bin/curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:$PORT/health)" = 200 ] && break
  /bin/kill -0 $pid 2>/dev/null || { echo "server died; see $BASE/logs/stdout.log" >&2; exit 1; }; /bin/sleep 1
done
OUT=$HERE/../data/raw; cd $HERE/../../..
for t in ${(s:,:)EVALS}; do
  n=${QS_N:-200}; extra=(); [ $t = humaneval ] && n=${QS_N:-164}; [ $t = tools_long ] && { n=25; extra=(--needle-lengths 32768) }
  EVAL_API_KEY=$(<$BASE/api-key) uv run python -m evals.run --base-url http://127.0.0.1:$PORT/v1 --model $MODEL \
    --tasks $t --n $n --seed 0 --no-thinking $extra --out $OUT/evals-$t-$LABEL.jsonl || echo "[$LABEL] eval $t failed"
done
# agent tasks: 20 min cap each, so a looping model costs a failed task and not the night
for ((i=1; i<=REPS; i++)); do for task in S-bugfix F-feature; do
  /usr/bin/perl -e 'alarm shift; exec @ARGV' 1200 ${QS_WORKTASK:?set QS_WORKTASK} $LABEL-$task-$i $task \
    http://127.0.0.1:$PORT $MODEL $BASE/api-key $BASE/logs/server.log || echo "[$LABEL] $task-$i rc=$?"
done; done
/usr/bin/grep -E "MTP\[[0-9]+\] finish=" $BASE/logs/server.log > $OUT/mtp-quality-$LABEL.log   # counters only, no text
