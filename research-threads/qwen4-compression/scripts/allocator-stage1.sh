#!/usr/bin/env bash
# allocator-v2.md, "Stage 1 predeclaration". One GPU job (run it through the GPU wrapper): one research-server
# session, `tools` n=200 seed 0 on the base first, then on each arm (settings applied before the first request).
# Env: SEED (default 0), OMLX_SRC, the harness OMLX_* variables (port 8011), BASE_DIR, ARM_DIRS (space-separated checkpoint directories), OUT.
set -euo pipefail
PY="$OMLX_SRC/.venv/bin/python"; here="$(cd "$(dirname "$0")" && pwd)"; export PYTHONPATH="$(cd "$here/../../.." && pwd)"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"; "$PY" -m harness.server stop >/dev/null 2>&1 || true' EXIT
mkdir -p "$OUT" "$tmp/models"
for d in "$BASE_DIR" $ARM_DIRS; do ln -s "$d" "$tmp/models/$(basename "$d")"; done
export OMLX_MODEL_DIR="$tmp/models"
cat > "$tmp/settings.json" <<'J'
{"trust_remote_code": true, "mtp_enabled": false, "mtp_fixed_depth": null, "mtp_adaptive_max_depth": null,
 "specprefill_enabled": false, "qwen4_ple_ssd_offload": false}
J
for d in "$BASE_DIR" $ARM_DIRS; do
  m="$(basename "$d")"
  "$PY" -m harness.server stop >/dev/null 2>&1 || true
  MODEL="$m" "$PY" -m harness.server start
  MODEL="$m" "$PY" -m harness.server settings --json "$tmp/settings.json" > "$OUT/settings-readback-$m.json"
  "$PY" -m evals.run --base-url "http://${OMLX_HOST:-127.0.0.1}:${OMLX_PORT:-8011}/v1" --model "$m" --revision "$m" \
    --tasks tools --n 200 --seed "${SEED:-0}" --no-thinking --out "$OUT/evals-tools-$m.jsonl"
done
