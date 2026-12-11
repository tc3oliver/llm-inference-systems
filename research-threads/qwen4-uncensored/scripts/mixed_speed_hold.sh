#!/usr/bin/env bash
# One speed hold (run it under gpu-run): start a research server, run the multi-prompt MTP harness for the given arms
# at MTP off and fixed depth 2, stop the server. Short on purpose, so a hold stays under about 20 minutes.
#   QU_ENV=<env file> mixed_speed_hold.sh SEED OUT.jsonl ARM [ARM ...]
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
source "${QU_ENV:?QU_ENV}"
seed="$1"; out="$2"; shift 2; cd "$repo"
[[ "${OMLX_PORT:-8011}" != 8000 ]] || { echo "refusing port 8000" >&2; exit 1; }
trap 'uv run python -m harness.server stop >/dev/null 2>&1' EXIT
uv run python -m harness.server init-base >/dev/null && uv run python -m harness.server preflight && uv run python -m harness.server start || exit 1
rc=0
uv run python research-threads/qwen4-uncensored/scripts/mtp_multiprompt.py --arms "$@" --out "$out" --per-kind "${PER_KIND:-3}" --blocks 1 \
  --seed "$seed" --settings off d2 || rc=$?
exit $rc
