#!/usr/bin/env bash
# End-to-end A/B of the FP8 indexer gate on one leased GPU, arms alternated in one session.
#
#   gpu-lease run -n 1 -- e2e_run.sh <out-dir> <model-dir> <ext-mounts-file> <patched-overlay.py> [plan]
#
# plan is a list of label:overlay:what[:NAME=VALUE[:host.py=module/path,...]] items run in order, e.g. the default
#   base:none:gsm+decode patched:OVL:gsm+decode patched:OVL:decode base:none:decode
# (OVL is replaced by <patched-overlay.py>). One server start per item; GSM8K-50 and the
# 32K decode client run against it, then it is stopped.
set -euo pipefail
out=${1:?out}; model=${2:?model}; ext=${3:?ext}; ovl=${4:?overlay}; shift 4
plan=${*:-"base:none:gsm+decode patched:OVL:gsm+decode patched:OVL:decode base:none:decode"}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
mkdir -p "$out"
port=${PORT:-18431}
ctx_words=${CTX_WORDS:-30000}
image=${IMAGE:-vllm/vllm-openai-rocm:qwen4}
printf '{"kind": "meta", "image": "%s", "image_id": "%s", "ext_mounts": %s, "overlay_sha1": "%s", "ctx_words": %s, "plan": "%s"}\n' \
  "$image" "$(docker image inspect -f '{{.Id}}' "$image" | cut -c8-19)" "$(test -s "$ext" && echo true || echo false)" \
  "$(sha1sum "$ovl" | cut -c1-12)" "$ctx_words" "$plan" >> "$out/meta.jsonl"
round=0
for item in $plan; do
  IFS=: read -r label overlay what flag extras <<<"$item"
  [[ "$overlay" == OVL ]] && overlay=$ovl
  log="$out/server-$round-$label.log"
  ovls=${EXTRA_OVERLAYS:-}; [[ -n "$extras" ]] && ovls=${extras//,/ }
  EXTRA_OVERLAYS="$ovls" SERVE_ENV="${flag:+$flag}" "$here/serve_arm.sh" "$label" "$port" "$model" "$ext" "$overlay" \
     --max-model-len ${MAX_MODEL_LEN:-40960} > "$log" 2>&1 &
  spid=$!
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1 && break
    kill -0 $spid 2>/dev/null || { echo "server died: $log" >&2; exit 1; }
    sleep 5
  done
  echo "$(date +%T) round $round $label up" >&2
  if [[ "$what" == *gsm* ]]; then
    (cd "$repo" && uv run python -m evals.run --base-url "http://127.0.0.1:$port/v1" --model qwen4 \
       --tasks gsm8k --n 50 --seed 0 --no-thinking --max-tokens 1024 \
       --revision "$label" --out "$out/gsm8k-$label.jsonl") >> "$out/client.log" 2>&1 || true
  fi
  if [[ "$what" == *decode* ]]; then
    python3 "$here/decode_client.py" --url "http://127.0.0.1:$port" --arm "$label" --round "$round" \
       --ctx-words "$ctx_words" --conc 1 8 --reps 3 --out "$out/decode.jsonl" >> "$out/client.log" 2>&1
  fi
  if [[ "$what" == *scen* ]]; then
    python3 "$here/scenarios_client.py" --url "http://127.0.0.1:$port" --arm "$label" --round "$round" \
       ${SCEN_ARGS:-} --out "$out/scenarios.jsonl" >> "$out/client.log" 2>&1
  fi
  if [[ "$what" == *ttft* ]]; then
    for w in ${TTFT_WORDS:-8192 32000}; do
      python3 "$here/decode_client.py" --url "http://127.0.0.1:$port" --arm "$label" --round "$round" \
         --ctx-words "$w" --max-tokens 1 --conc 1 --reps ${TTFT_REPS:-5} --seed-base "$w" \
         --out "$out/ttft.jsonl" >> "$out/client.log" 2>&1
    done
  fi
  docker stop "qsa-e2e-$label-$port" >/dev/null 2>&1 || true
  wait $spid 2>/dev/null || true
  round=$((round + 1))
done
