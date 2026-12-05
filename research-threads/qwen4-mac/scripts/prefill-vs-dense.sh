#!/usr/bin/env bash
# Run config/14-prefill-vs-dense.yaml: three rounds, the arm order of the config in each round.
#   OUT_DIR          where prefill-vs-dense-<arm>.jsonl files go
#   MODEL_<ARM> / REV_<ARM>   served model id and revision per arm: DENSE27B_PLAIN, DENSE27B_PROD, QWEN4_OQ4H, QWEN4_OQ4E
# The server (harness.server, OMLX_* env) must already be running and list all three models.
set -euo pipefail
cfg="${CONFIG:-$(dirname "$0")/../config/14-prefill-vs-dense.yaml}"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
for r in 0 1 2; do
  arms=$(uv run python - "$cfg" "$r" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
seen = []
for x in c["cells"]:
    a = x["name"].split("/")[0]
    if x["repeat_offset"] == int(sys.argv[2]) and a not in seen:
        seen.append(a)
print(*seen)
PY
)
  for arm in $arms; do
    var=$(echo "$arm" | tr 'a-z-' 'A-Z_')
    m="MODEL_$var"; v="REV_$var"
    uv run python - "$cfg" "$r" "$arm" "$tmp/cell.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c["cells"] = [x for x in c["cells"] if x["repeat_offset"] == int(sys.argv[2]) and x["name"].startswith(sys.argv[3] + "/")]
yaml.safe_dump(c, open(sys.argv[4], "w"), sort_keys=False)
PY
    MODEL="${!m}" MODEL_REVISION="${!v}" uv run python -m harness.run \
      --config "$tmp/cell.yaml" --out "$OUT_DIR/prefill-vs-dense-$arm.jsonl"
  done
done
