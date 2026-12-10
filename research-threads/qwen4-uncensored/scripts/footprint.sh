#!/usr/bin/env bash
# Memory after load plus one 8K request: server RSS, physical footprint (footprint), and the engine pool's model memory.
#   QU_ENV=<env> footprint.sh <model-id>      writes $OUT_DIR/footprint-<model>.json (numbers only)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
out_pre="${OUT_DIR:-}"; [[ -n "${QU_ENV:-}" ]] && source "$QU_ENV"; [[ -n "$out_pre" ]] && OUT_DIR="$out_pre"
m="${1:?model}"; cd "$repo"; tmp="$(mktemp -d)"
"$here/run-item.sh" load "$m" >/dev/null 2>&1; sleep 20
uv run python - "$here/../config/speed-matrix.yaml" "$tmp/c.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c["cells"] = [x for x in c["cells"] if x["name"] == "d2/code/8k" and x["repeat_offset"] == 0]
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False, width=200)
PY
pid="$(pgrep -f omlx-server | head -1)"
rss1=$(ps -o rss= -p "$pid"); fp1=$(footprint -p "$pid" 2>/dev/null | awk '/Footprint:/{print $(NF-5), $(NF-4); exit}')
MODEL="$m" uv run python -m harness.run --config "$tmp/c.yaml" --out "$tmp/r.jsonl" >/dev/null 2>&1
rss2=$(ps -o rss= -p "$pid"); fp2=$(footprint -p "$pid" 2>/dev/null | awk '/Footprint:/{print $(NF-5), $(NF-4); exit}')
pool=$(uv run python -m harness.server status | python3 -c "import json,sys; print(json.load(sys.stdin)['health']['engine_pool']['current_model_memory'])")
printf '{"model":"%s","rss_kb_after_load":%s,"footprint_after_load":"%s","rss_kb_after_8k":%s,"footprint_after_8k":"%s","engine_pool_model_memory_bytes":%s}\n' \
  "$m" "$rss1" "$fp1" "$rss2" "$fp2" "$pool" > "$OUT_DIR/footprint-$m.json"
cat "$OUT_DIR/footprint-$m.json"
