#!/usr/bin/env bash
# oqh-fusion-fix.md: oQ4h-hc8 and oQ4e on the stock and the patched oMLX build, three rounds of
# config/04-model-pair-grid.yaml, build order alternating each round.
#   BIN_STOCK / BIN_PATCHED   omlx entry points of the two builds
#   SRC_STOCK / SRC_PATCHED   their source checkouts (server_git_sha is read from these)
#   BUILDS                    optional, N builds instead of two: space-separated name:bin:src:suffix
#                             entries, an empty suffix marking the baseline, with an optional fifth field
#                             KEY=VALUE set in that build's server environment. The first build of round r is
#                             build r mod N. Unset keeps the BIN_/SRC_/SUFFIX behaviour above exactly.
#   OUT_DIR                   where the jsonl files go
#   REV_E / REV_H             revisions of oQ4e and oQ4h-hc8
#   CFG / TAG / SUFFIX        optional: another config, the output file prefix, the patched arm's marker
# The other OMLX_* env must point at the research server; it must be stopped when this starts.
set -euo pipefail
cfg="${CFG:-$(dirname "$0")/../config/04-model-pair-grid.yaml}"; tag="${TAG:-oqhfix}"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"; uv run python -m harness.server stop >/dev/null 2>&1 || true' EXIT
E=Qwen4-35B-A3B-oQ4e-mtp; H=Qwen4-35B-A3B-oQ4h-hc8-mtp
if [[ -z ${BUILDS:-} ]]; then
  BUILDS="stock:$BIN_STOCK:$SRC_STOCK: patched:$BIN_PATCHED:$SRC_PATCHED:${SUFFIX:--oqh-fused}"
fi
read -ra builds <<<"$BUILDS"
n=${#builds[@]}

for r in 0 1 2; do
  uv run python - "$cfg" "$r" "$tmp/round.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c["cells"] = [x for x in c["cells"] if x["repeat_offset"] == int(sys.argv[2])]
yaml.safe_dump(c, open(sys.argv[3], "w"), sort_keys=False)
PY
  for ((i = 0; i < n; i++)); do
    IFS=: read -r _ bin src suffix serverenv <<<"${builds[(r + i) % n]}"
    uv run python -m harness.server stop >/dev/null 2>&1 || true
    env ${serverenv:+"$serverenv"} OMLX_BIN=$bin OMLX_SRC=$src uv run python -m harness.server start
    for m in $H $E; do
      if [[ $m == "$H" ]]; then rev=$REV_H; else rev=$REV_E; fi
      OMLX_SRC=$src MODEL=$m MODEL_REVISION="$rev$suffix" uv run python -m harness.run \
        --config "$tmp/round.yaml" --out "$OUT_DIR/$tag-$m$suffix.jsonl"
    done
  done
done
