#!/usr/bin/env bash
# Queue full-vocabulary KL of one checkpoint on the selection, multilingual and final sets (one gpu-run hold each).
#   quality_kl.sh <label> <model-dir> [prio]
# Env: PY (interpreter with mlx and an oMLX checkout), OMLX_SRC, SRC (BF16 dir), CACHE_ROOT (default ~/.cache/quant-kl),
#      OUT_DIR (default ../data), LOG_DIR, GPU_RUN. The final set is guarded by the ledger: a second run is refused.
set -euo pipefail
L=$1; DIR=$2; PRIO=${3:-20}
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
: "${OUT_DIR:=$here/../data}" "${CACHE_ROOT:=$HOME/.cache/quant-kl}" "${LOG_DIR:=${TMPDIR:-/tmp}}"
: "${GPU_RUN:=$HOME/Developer/scratch/qu-run/bin/gpu-run}"
for set in ${SETS:-selection multi final}; do
  cache="$CACHE_ROOT/qwen4u-$set-v1"
  ( cd "$repo" && PYTHONPATH="$repo" OMLX_SRC="${OMLX_SRC:?}" nohup "$GPU_RUN" "$PRIO" "kl-$L-$set" "${PY:?}" -u -m tools.quant_kl score \
      --cache "$cache" --model "$DIR" --source "${SRC:?}" --full-kl \
      --out "$OUT_DIR/quality-$set-kl-$L.jsonl" --per-seq "$OUT_DIR/quality-$set-perseq-$L.npz" \
      > "$LOG_DIR/kl-$L-$set.log" 2>&1 & )
done
