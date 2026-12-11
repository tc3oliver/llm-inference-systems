#!/usr/bin/env bash
# Queue every stage of the per-checkpoint suite through gpu-run (one lock hold per stage, each under about 20 minutes).
#   QU_ENV=<env file> quality_queue.sh <label> <model-dir> [prio]
# Links the checkpoint into $OMLX_MODEL_DIR under its directory name, then queues the stages. Read the rows afterwards:
# gpu-run's own exit code does not prove the model loaded.
set -euo pipefail
L=$1; DIR=$2; PRIO=${3:-20}
here="$(cd "$(dirname "$0")" && pwd)"
set -a; source "${QU_ENV:?QU_ENV}"; set +a
M=$(basename "$DIR"); ln -sfn "$DIR" "$OMLX_MODEL_DIR/$M"
for s in code needle needle128 reason vision_zh refusal; do
  nohup "${GPU_RUN:-$HOME/Developer/scratch/qu-run/bin/gpu-run}" "$PRIO" "suite-$L-$s" bash "$here/quality_suite.sh" "$M" "$L" "$s" \
    > "${LOG_DIR:-${TMPDIR:-/tmp}}/suite-$L-$s.log" 2>&1 &
done
