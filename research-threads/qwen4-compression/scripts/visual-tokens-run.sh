#!/usr/bin/env bash
# visual-tokens.md. One GPU job (run it through the GPU wrapper): one server start, then
#   score  60 seeded vision cases at 448/320/256 px, sides interleaved per case (matched in time)
#   sweep  12 cases at 448/896/1344 px upscaled, TTFT only
# Env: OMLX_SRC, the harness OMLX_* variables (port 8011), OUT, OMLX_MODEL_DIR; MODEL defaults to the production checkpoint name.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
PY="$OMLX_SRC/.venv/bin/python"; export PYTHONPATH="$repo"
MODEL="${MODEL:-Qwen4-35B-A3B-oQ4h-hc8-mtp}"; export MODEL
mkdir -p "$OUT"; trap '"$PY" -m harness.server stop >/dev/null 2>&1 || true' EXIT
"$PY" -m harness.server stop >/dev/null 2>&1 || true
"$PY" -m harness.server start
url="http://${OMLX_HOST:-127.0.0.1}:${OMLX_PORT:-8011}/v1"
"$PY" -m tools.optkit.vision_budget --base-url "$url" --model "$MODEL" --api-key "${OMLX_API_KEY:-}" --sides 448,320,256 --n 60 --out "$OUT/score-oq4h.jsonl"
"$PY" -m tools.optkit.vision_budget --base-url "$url" --model "$MODEL" --api-key "${OMLX_API_KEY:-}" --sides 448,896,1344 --n 12 --out "$OUT/sweep-oq4h.jsonl"
