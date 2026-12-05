#!/usr/bin/env bash
# oqh-fusion-fix.md: oQ4h-hc8 and oQ4e on the stock and the patched oMLX build, three rounds of
# config/04-model-pair-grid.yaml, build order alternating each round.
#   BIN_STOCK / BIN_PATCHED   omlx entry points of the two builds
#   SRC_STOCK / SRC_PATCHED   their source checkouts (server_git_sha is read from these)
#   OUT_DIR                   where the jsonl files go
#   REV_E / REV_H             revisions of oQ4e and oQ4h-hc8
#   CFG / TAG / SUFFIX       optional: another config, the output file prefix, the patched arm's marker
#                  optional: another round-structured config, and the output file prefix
# The other OMLX_* env must point at the research server; it must be stopped when this starts.
set -euo pipefail
cfg="${CFG:-$(dirname "$0")/../config/04-model-pair-grid.yaml}"; tag="${TAG:-oqhfix}"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"; uv run python -m harness.server stop >/dev/null 2>&1 || true' EXIT
E=Qwen4-35B-A3B-oQ4e-mtp; H=Qwen4-35B-A3B-oQ4h-hc8-mtp

for r in 0 1 2; do
  uv run python - "$cfg" "$r" "$tmp/round.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c["cells"] = [x for x in c["cells"] if x["repeat_offset"] == int(sys.argv[2])]
yaml.safe_dump(c, open(sys.argv[3], "w"), sort_keys=False)
PY
  if (( r % 2 == 0 )); then order="stock patched"; else order="patched stock"; fi
  for build in $order; do
    uv run python -m harness.server stop >/dev/null 2>&1 || true
    if [[ $build == patched ]]; then bin=$BIN_PATCHED; src=$SRC_PATCHED; suffix="${SUFFIX:--oqh-fused}"
    else bin=$BIN_STOCK; src=$SRC_STOCK; suffix=""; fi
    OMLX_BIN=$bin OMLX_SRC=$src uv run python -m harness.server start
    for m in $H $E; do
      if [[ $m == "$H" ]]; then rev=$REV_H; else rev=$REV_E; fi
      OMLX_SRC=$src MODEL=$m MODEL_REVISION="$rev$suffix" uv run python -m harness.run \
        --config "$tmp/round.yaml" --out "$OUT_DIR/$tag-$m$suffix.jsonl"
    done
  done
done
