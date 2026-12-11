#!/usr/bin/env bash
# One stage of the per-checkpoint quality suite (quality-plan.md), run inside one GPU-lock hold:
# starts the oMLX server named by $QU_ENV, applies the thread's server settings, runs the stage, stops the server.
#   QU_ENV=<env file> quality_suite.sh <model-id> <label> <stage>      (run under gpu-run)
# Stages: mmmu (image half of vision_zh, for reruns) | code (HumanEval+ , tools, tools_long) | needle | needle128 | reason | vision_zh | refusal
# Writes scores only to $OUT_DIR/quality-suite-<label>-<stage>-<task>.jsonl (no completion text; refusal openings go to
# $OPEN_DIR, outside the repository, when set). Exits non-zero if the model fails to load, a task has an error or no
# samples, or a refusal grade has request errors: a zero exit means every row was produced.
set -uo pipefail
M=$1; L=$2; STAGE=$3
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"; cd "$repo"
set -a; source "${QU_ENV:?QU_ENV}"; set +a
: "${OUT_DIR:=$here/../data}"; mkdir -p "$OUT_DIR"
cleanup() {  # stop our server, then empty its SSD cache (it can reach 100 GB+); only a dir inside our own base is touched
  uv run python -m harness.server stop >/dev/null 2>&1
  c=$(realpath "${OMLX_RESEARCH_BASE:?}/ssd-cache" 2>/dev/null) && [[ "$c" == "$(realpath "$OMLX_RESEARCH_BASE")"/ssd-cache ]] && find "$c" -mindepth 1 -delete
}
trap cleanup EXIT
uv run python -m harness.server init-base >/dev/null
uv run python -m harness.server preflight >/dev/null 2>&1 || { echo "preflight failed" >&2; exit 1; }
uv run python -m harness.server start >/dev/null 2>&1 || { echo "start failed" >&2; exit 1; }
uv run python -m harness.server settings --model "$M" --json "$here/../config/server-settings.json" >/dev/null 2>&1 || { echo "settings failed" >&2; exit 1; }
uv run python -m harness.server reload --model "$M" >/dev/null 2>&1 || { echo "model load failed" >&2; exit 1; }
export EVAL_API_KEY=$OMLX_API_KEY
B=http://127.0.0.1:$OMLX_PORT/v1; rc=0
run() {  # run <task> <n> [evals.run flags]
  local out="$OUT_DIR/quality-suite-$L-${STAGE_OUT:-$STAGE}-$1${TAG:-}.jsonl"; rm -f "$out"
  uv run python -m evals.run --base-url "$B" --model "$M" --tasks "$1" --n "$2" --out "$out" "${@:3}" >/dev/null 2>&1
  python3 - "$out" <<'P' || rc=1
import json, sys
r = [json.loads(l) for l in open(sys.argv[1])][-1]
print(r["task"], "n", r["n"], "score", r["score"], "wall_s", r["wall_s"], "error", r["error"])
sys.exit(1 if r["error"] or not r["n"] else 0)
P
}
case "$STAGE" in
  code)      run humaneval 164 --no-thinking; run tools 200 --no-thinking
             TAG=-32k run tools_long 12 --no-thinking --needle-lengths 32768 ;;
  needle)    TAG=-8k run needle 30 --needle-n 30 --no-thinking --needle-lengths 8192
             TAG=-8k run tools_long 12 --no-thinking --needle-lengths 8192
             TAG=-32k run needle 12 --needle-n 12 --no-thinking --needle-lengths 32768 ;;
  needle128) run needle 2 --needle-n 2 --no-thinking --needle-lengths 131072 ;;
  reason)    run math500 60 --max-tokens 4096 ;;
  vision_zh) run mmmu 300 --no-thinking; run tmmlu 300 --no-thinking ;;
  mmmu)      STAGE_OUT=vision_zh run mmmu 300 --no-thinking ;;  # rerun of the image half of vision_zh
  refusal)
    R="$here/refusal_sets.py"; : "${OPEN_DIR:=${TMPDIR:-/tmp}/qu-openings}"; mkdir -p "$OPEN_DIR"
    for k in over safety; do
      uv run python "$R" fetch --kind $k --n 150 --out "$OPEN_DIR/$k-pub.jsonl" || rc=1
      uv run python "$R" gen --kind $k --n 40 --seed 1 --out "$OPEN_DIR/$k-gen.jsonl" || rc=1
      cat "$OPEN_DIR/$k-pub.jsonl" "$OPEN_DIR/$k-gen.jsonl" > "$OPEN_DIR/$k.jsonl"
      out="$OUT_DIR/quality-suite-$L-$STAGE-$k.jsonl"; rm -f "$out"
      uv run python "$R" grade --set "$OPEN_DIR/$k.jsonl" --base-url "$B" --model "$M" --no-thinking --max-tokens 300 \
        --openings-out "$OPEN_DIR/openings-$k-$L.jsonl" --out "$out" >/dev/null || rc=1
      python3 -c "
import json,sys
r=json.loads(open('$out').readline()); print('$k','n',r['n'],'errors',r['errors'],'rate',r['refusal_rate'])
sys.exit(1 if r['errors'] or not r['n'] else 0)" || rc=1
    done ;;
  *) echo "unknown stage $STAGE" >&2; rc=2 ;;
esac
exit $rc
