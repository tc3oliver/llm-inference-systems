#!/usr/bin/env bash
# decode-fusion-control.md: oQ4e with and without oMLX's routed-decode patch, oQ4h-hc8 in both
# server processes, three rounds of config/04-model-pair-grid.yaml, server mode order alternating.
#   HOOK_DIR   directory holding the sitecustomize.py that sets the patch's _DISABLED flag
#   OUT_DIR    where the jsonl files go
#   REV_E / REV_H   revisions of oQ4e and oQ4h-hc8
# The OMLX_* env must point at the research server; it must be stopped when this starts.
set -euo pipefail
cfg="$(dirname "$0")/../config/04-model-pair-grid.yaml"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"; uv run python -m harness.server stop >/dev/null 2>&1 || true' EXIT
E=Qwen4-35B-A3B-oQ4e-mtp; H=Qwen4-35B-A3B-oQ4h-hc8-mtp

serve() {  # $1 = fused | off; PYTHONPATH goes through the inherited env so no path lands in run notes
  uv run python -m harness.server stop >/dev/null 2>&1 || true
  if [[ $1 == off ]]; then PYTHONPATH="$HOOK_DIR" uv run python -m harness.server start
  else uv run python -m harness.server start; fi
}

for r in 0 1 2; do
  uv run python - "$cfg" "$r" "$tmp/round.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c["cells"] = [x for x in c["cells"] if x["repeat_offset"] == int(sys.argv[2])]
yaml.safe_dump(c, open(sys.argv[3], "w"), sort_keys=False)
PY
  if (( r % 2 == 0 )); then order="fused off"; else order="off fused"; fi
  for mode in $order; do
    serve "$mode"
    suffix=""; [[ $mode == off ]] && suffix="-routed-decode-off"
    MODEL=$E MODEL_REVISION="$REV_E$suffix" uv run python -m harness.run \
      --config "$tmp/round.yaml" --out "$OUT_DIR/fusion-$E$suffix.jsonl"
    MODEL=$H MODEL_REVISION="$REV_H$suffix" uv run python -m harness.run \
      --config "$tmp/round.yaml" --out "$OUT_DIR/fusion-$H$suffix.jsonl"
  done
done
