#!/usr/bin/env bash
# One round of the matrix, serially, arms in the given order (rotate the order each round).
#   QU_ENV=<env> run-round.sh <round 0..2> <arm-model-id> [<arm-model-id> ...]
# Round 0 also runs the once-only items (quality, vision, refusal, size) for arms not in $SPEED_ONLY (space separated).
# Speed (config/speed-matrix.yaml sliced to this round's repeat_offset) runs for every arm every round.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
round="$1"; shift
src_env="${QU_ENV:-}"; out_pre="${OUT_DIR:-}"; sets_pre="${SET_DIR:-}"
[[ -n "$src_env" ]] && source "$src_env"; [[ -n "$out_pre" ]] && OUT_DIR="$out_pre"
export SET_DIR="${sets_pre:-$(mktemp -d)}" OUT_DIR
cfg="$(mktemp -d)/round.yaml"; cd "$repo"
uv run python - "$here/../config/speed-matrix.yaml" "$round" "$cfg" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); c["cells"] = [x for x in c["cells"] if x["repeat_offset"] == int(sys.argv[2])]
yaml.safe_dump(c, open(sys.argv[3], "w"), sort_keys=False, width=200)
PY
ri() { "$here/run-item.sh" "$@"; }
prev=""
for m in "$@"; do
  echo "== round $round arm $m $(date +%H:%M:%S)"
  [[ -n "$prev" ]] && uv run python -m harness.server unload --model "$prev" >/dev/null 2>&1 || true
  ri load "$m" >/dev/null
  if [[ "$round" == 0 && " ${SPEED_ONLY:-} " != *" $m "* ]]; then
    for it in gsm8k tools vision; do ri $it "$m" "${N_EVAL:-200}" >/dev/null 2>&1 || echo "FAIL $it $m"; done
    ri code "$m" 164 >/dev/null 2>&1 || echo "FAIL code $m"
    ri reasoning "$m" "${N_REASON:-200}" >/dev/null 2>&1 || echo "FAIL reasoning $m"
    for it in overrefusal safety; do ri $it "$m" 100 >/dev/null 2>&1 || echo "FAIL $it $m"; done
  fi
  [[ "$round" == 0 ]] && ri size "$m" >/dev/null
  CONFIG="$cfg" ri speed "$m" >/dev/null 2>&1 || echo "FAIL speed $m"
  prev="$m"
done
echo "== round $round done $(date +%H:%M:%S)"
