#!/usr/bin/env bash
# KL/top-1 of model dirs against a cached BF16 reference, with per-sequence output.
#   QU_ENV=<env file> score-arms.sh <cache-dir> <out-prefix> <model-dir> [<model-dir> ...]
# Writes <out-prefix>kl-<name>.jsonl and <out-prefix>perseq-<name>.npz into $OUT_DIR. Fails (non-zero, message on
# stderr) on a missing dir, a placeholder or missing shard, or an output that is not 5 rows plus the npz.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
out_pre="${OUT_DIR:-}"
[[ -n "${QU_ENV:-}" ]] && source "$QU_ENV"
[[ -n "$out_pre" ]] && OUT_DIR="$out_pre"  # an explicit OUT_DIR beats the env file
: "${OUT_DIR:?OUT_DIR}"
cache="$1"; pre="$2"; shift 2; rc=0; cd "$repo"
for m in "$@"; do
  n="$(basename "$m")"
  if [[ ! -d "$m" ]] || ls "$m" | grep -q -e PLACEHOLDER -e '\.tmp' || ! ls "$m"/model-*.safetensors >/dev/null 2>&1; then
    echo "ERROR $n: missing dir, placeholder or temporary shard" >&2; rc=1; continue; fi
  idx="$m/model.safetensors.index.json"
  [[ -f "$idx" ]] || { echo "ERROR $n: no safetensors index" >&2; rc=1; continue; }
  rm -f "$OUT_DIR/${pre}kl-$n.jsonl"
  PYTHONPATH="$repo" "$(dirname "$OMLX_BIN")/python" -m tools.quant_kl score --cache "$cache" --model "$m" \
    --out "$OUT_DIR/${pre}kl-$n.jsonl" --per-seq "$OUT_DIR/${pre}perseq-$n.npz" > "$OUT_DIR/.score-$n.log" 2>&1
  if [[ $(wc -l < "$OUT_DIR/${pre}kl-$n.jsonl" 2>/dev/null || echo 0) -ne 5 || ! -f "$OUT_DIR/${pre}perseq-$n.npz" ]]; then
    echo "ERROR $n: scoring failed, see $OUT_DIR/.score-$n.log" >&2; rc=1; continue; fi
  grep '^all' "$OUT_DIR/.score-$n.log"; rm -f "$OUT_DIR/.score-$n.log"
done
exit $rc
