#!/bin/zsh
# ABBA pair of OMLX_MTP_SHORT_COPY on one source tree, on :18000. Run under the GPU job wrapper.
#   pair.sh <worktree> <release-dir> <model-dir> <work-dir>
set -eu
WT=$1 REL=$2 MODEL=$3 WORK=$4
HERE=${0:A:h}
PY=$REL/.venv/bin/python
PORT=18000
/usr/sbin/lsof -nP -iTCP:$PORT -sTCP:LISTEN -t >/dev/null 2>&1 && { echo "port $PORT busy" >&2; exit 75; }
pid=
stop() { if [ -n "$pid" ]; then kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true; pid=; fi; }
trap stop EXIT INT TERM
for run in a1:0 b1:1 b2:1 a2:0; do
  label=${run%:*} flag=${run#*:} base=$WORK/base-${run%:*}
  rm -rf $base/ssd-cache
  $PY $HERE/../../qwen4-serving/benchmarks/prep_base.py $base --release-dir $REL --model-path $MODEL --port $PORT >/dev/null
  OMLX_MTP_SHORT_COPY=$flag OMLX_BASE_PATH=$base PYTHONPATH=$WT $REL/.venv/bin/omlx serve --port $PORT > $base/logs/stdout.log 2>&1 &
  pid=$!
  for i in {1..300}; do
    curl -s -f --max-time 3 http://127.0.0.1:$PORT/health >/dev/null && break
    kill -0 $pid || { echo "server died; see $base/logs/stdout.log" >&2; exit 1; }
    sleep 1
  done
  $PY $HERE/pair_client.py --port $PORT --api-key-file $base/api-key --model ${MODEL:t} --out $WORK/$label.jsonl
  stop
  rm -rf $base/ssd-cache
  echo "$label done"
done
