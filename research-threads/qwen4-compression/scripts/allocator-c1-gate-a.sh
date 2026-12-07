#!/usr/bin/env bash
# allocator-v2.md, candidate C1, gate A. One GPU job (run it through the GPU wrapper):
#   1. quant_kl score of C1 against the cached BF16 reference
#   2. one research-server session: evals tools n=200 on oQ4h-hc8, then on C1 (settings applied before the first request)
# Env: OMLX_SRC, the harness OMLX_* variables (port 8011), BASE_DIR, C1_DIR (checkpoint directories), KL_CACHE, OUT.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
PY="$OMLX_SRC/.venv/bin/python"; export PYTHONPATH="$repo"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"; "$PY" -m harness.server stop >/dev/null 2>&1 || true' EXIT
mkdir -p "$OUT" "$tmp/models"
for d in "$BASE_DIR" "$C1_DIR"; do ln -s "$d" "$tmp/models/$(basename "$d")"; done
export OMLX_MODEL_DIR="$tmp/models"
c1="$(basename "$C1_DIR")"; base="$(basename "$BASE_DIR")"
"$PY" -m tools.quant_kl score --cache "$KL_CACHE" --model "$C1_DIR" --out "$OUT/kl-$c1.jsonl"
cat > "$tmp/settings.json" <<'J'
{"trust_remote_code": true, "mtp_enabled": false, "mtp_fixed_depth": null, "mtp_adaptive_max_depth": null,
 "specprefill_enabled": false, "qwen4_ple_ssd_offload": false}
J
for m in "$base" "$c1"; do
  "$PY" -m harness.server stop >/dev/null 2>&1 || true
  MODEL="$m" "$PY" -m harness.server start
  MODEL="$m" "$PY" -m harness.server settings --json "$tmp/settings.json" > "$OUT/settings-readback-$m.json"
  "$PY" -m evals.run --base-url "http://${OMLX_HOST:-127.0.0.1}:${OMLX_PORT:-8011}/v1" --model "$m" --revision "$m" \
    --tasks tools --n 200 --seed 0 --no-thinking --out "$OUT/evals-tools-$m.jsonl"
done
