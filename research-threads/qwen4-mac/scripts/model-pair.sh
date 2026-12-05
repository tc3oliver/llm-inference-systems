#!/usr/bin/env bash
# Run config/04-model-pair-grid.yaml (or CONFIG) one round at a time, alternating which model
# goes first, so both arms share each stretch of machine time.
#   MODEL_A / MODEL_B         model ids as the server lists them
#   REV_A / REV_B             revisions written into model_revision
#   OUT_DIR                   where pair-<model>.jsonl files go
# The server (harness.server, OMLX_* env) must already be running and list both.
set -euo pipefail
cfg="${CONFIG:-$(dirname "$0")/../config/04-model-pair-grid.yaml}"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
for r in 0 1 2; do
  uv run python - "$cfg" "$r" "$tmp/round.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c["cells"] = [x for x in c["cells"] if x["repeat_offset"] == int(sys.argv[2])]
yaml.safe_dump(c, open(sys.argv[3], "w"), sort_keys=False)
PY
  if (( r % 2 == 0 )); then order="A B"; else order="B A"; fi
  for arm in $order; do
    m="MODEL_$arm"; v="REV_$arm"
    MODEL="${!m}" MODEL_REVISION="${!v}" uv run python -m harness.run \
      --config "$tmp/round.yaml" --out "$OUT_DIR/pair-${!m}.jsonl"
  done
done
