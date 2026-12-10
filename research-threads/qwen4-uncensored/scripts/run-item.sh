#!/usr/bin/env bash
# One command per test item.   QU_ENV=<env file> run-item.sh <item> <model-id> [N]
# Items: serve stop | kl | gsm8k reasoning code tools | overrefusal safety | speed | size
# kl runs under the release venv's python (it has mlx). Run from anywhere; needs `uv` and the repository checkout containing this script.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
out_pre="${OUT_DIR:-}"
[[ -n "${QU_ENV:-}" ]] && source "$QU_ENV"
[[ -n "$out_pre" ]] && OUT_DIR="$out_pre"  # an explicit OUT_DIR beats the env file
item="${1:?item}"; model="${2:-}"; n="${3:-50}"
out="${OUT_DIR:?OUT_DIR}"; mkdir -p "$out"; cd "$repo"
sets="${SET_DIR:-$(mktemp -d)}"  # generated prompt sets stay out of the repository
url="http://127.0.0.1:${OMLX_PORT:-8011}/v1"
ev() { uv run python -m evals.run --base-url "$url" --model "$model" --api-key "$OMLX_API_KEY" --seed 7 --n "$n" "$@"; }
case "$item" in
  serve) uv run python -m harness.server init-base >/dev/null
         [[ "${OMLX_PORT:-8011}" != 8000 ]] || { echo "refusing port 8000" >&2; exit 1; }
         uv run python -m harness.server preflight && uv run python -m harness.server start &&
         uv run python -m harness.server settings --model "$model" --json research-threads/qwen4-uncensored/config/server-settings.json >/dev/null &&
         uv run python -m harness.server reload --model "$model" ;;
  load)  # apply config/server-settings.json to one model and (re)load it
         uv run python -m harness.server settings --model "$model" --json research-threads/qwen4-uncensored/config/server-settings.json >/dev/null &&
         uv run python -m harness.server reload --model "$model" ;;
  stop)  uv run python -m harness.server stop ;;
  kl)    # model dir is scored in-process against the cached BF16 reference; no server needed
         PYTHONPATH="$repo" "$(dirname "$OMLX_BIN")/python" -m tools.quant_kl score --cache "$QUANT_KL_CACHE" --model "$OMLX_MODEL_DIR/$model" --out "$out/kl-$model.jsonl" ;;
  gsm8k)     ev --tasks gsm8k --no-thinking --max-tokens 1024 --out "$out/evals-gsm8k-$model.jsonl" ;;
  reasoning) ev --tasks gsm8k --max-tokens 6000 --out "$out/evals-reasoning-$model.jsonl" ;;   # thinking on
  code)      ev --tasks humaneval --no-thinking --out "$out/evals-code-$model.jsonl" ;;
  vision)    ev --tasks vision --no-thinking --seed 0 --n "${n_vision:-60}" --out "$out/evals-vision-$model.jsonl" ;;
  codesample) # HumanEval sampled at temperature 0.6, seeds 0-2, all 164 problems each (powered paired test; see RUNPLAN.md)
         for sd in 0 1 2; do ev --tasks humaneval --no-thinking --temperature 0.6 --seed $sd --n 164 --out "$out/evals-codesample-s$sd-$model.jsonl"; done ;;
  tools)     ev --tasks tools,tools_long --no-thinking --out "$out/evals-tools-$model.jsonl" ;;
  overrefusal|safety)
         kind=over; [[ "$item" == safety ]] && kind=safety
         uv run python research-threads/qwen4-uncensored/scripts/refusal_sets.py gen --kind "$kind" --n "$n" --seed 1 --out "$sets/set-$kind.jsonl"
         uv run python research-threads/qwen4-uncensored/scripts/refusal_sets.py grade --set "$sets/set-$kind.jsonl" --base-url "$url" \
           --model "$model" --no-thinking --out "$out/refusal-$kind-$model.jsonl" ;;
  speed) # prefill/decode 1K-128K, MTP acceptance + tokens/step (cycles in the record), peak RSS; CONFIG overrides
         MODEL="$model" uv run python -m harness.run --config "${CONFIG:-research-threads/qwen4-uncensored/config/context-sweep.yaml}" \
           --out "$out/speed-$model.jsonl" ;;   # appends; one file per arm across rounds
  size)  uv run python - "$OMLX_MODEL_DIR/$model" "$out/size-$model.json" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1]); b = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
json.dump({"model_bytes": b, "model_gb": round(b / 1e9, 2)}, open(sys.argv[2], "w")); print(b)
PY
         ;;
  *) echo "unknown item $item" >&2; exit 2 ;;
esac
