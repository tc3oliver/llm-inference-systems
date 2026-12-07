#!/usr/bin/env bash
# Task #38: prefix-hit TTFT + one torch-profiled hit per round, arms off / gather / perhead on one GPU.
#   gpu-lease run -n 1 -- prefix_hit_trace.sh <out-dir> <model-dir> <overlay-dir>
# Rounds: off gather perhead perhead gather off; one server start each. Port 18947, container
# qsa-e2e-p38<arm>-18947 (names used by no other script). Overlays as e2e-prefill-perhead.
# PROBE=<dir with sitecustomize.py>: no profiler; mount it and set HOSTPROBE=1 (host-time probe), REPS reps.
set -euo pipefail
out=${1:?out}; model=${2:?model}; ovd=${3:?overlay dir}
here=$(cd "$(dirname "$0")" && pwd)
port=18947; export IMAGE=vllm/vllm-openai-rocm:qwen4-gfx942
mkdir -p "$out"; : > "$out/ext-empty"
round=0
for arm in off gather perhead perhead gather off; do
  case $arm in
    off) ovl="" ;;
    gather) ovl="$ovd/qsa.py=models/qwen4_exp/amd/qsa.py $ovd/qsa_aiter_prefill_unbounded.py=models/qwen4_exp/amd/ops/qsa_aiter_prefill.py" ;;
    perhead) ovl="$ovd/qsa.py=models/qwen4_exp/amd/qsa.py $ovd/qsa_aiter_prefill_perhead.py=models/qwen4_exp/amd/ops/qsa_aiter_prefill.py" ;;
  esac
  prof="$out/prof/r$round-$arm"; [[ -z "${PROBE:-}" ]] && { mkdir -p "$prof"; chmod 777 "$prof"; }
  log="$out/server-$round-$arm.log"
  if [[ -n "${PROBE:-}" ]]; then
    EXTRA_OVERLAYS="$ovl" SERVE_DOCKER_ARGS="-v $(readlink -f "$PROBE"):/hostprobe:ro -e HOSTPROBE=1 -e PYTHONPATH=/hostprobe:/usr/local/lib/python3.14/dist-packages/_rocm_sdk_core/share/amd_smi" \
      "$here/serve_arm.sh" "p38$arm" "$port" "$model" "$out/ext-empty" none --max-model-len 131072 > "$log" 2>&1 &
  else
    EXTRA_OVERLAYS="$ovl" SERVE_DOCKER_ARGS="-v $prof:/prof" "$here/serve_arm.sh" "p38$arm" "$port" "$model" "$out/ext-empty" none \
      --max-model-len 131072 \
      --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/prof", "torch_profiler_with_stack": true, "torch_profiler_use_gzip": false}' \
      > "$log" 2>&1 &
  fi
  spid=$!
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1 && break
    kill -0 $spid 2>/dev/null || { echo "server died: $log" >&2; exit 1; }
    sleep 5
  done
  echo "$(date -Is) round $round $arm up" >> "$out/order.log"
  python3 "$here/prefix_hit_trace.py" --url "http://127.0.0.1:$port" --arm "$arm" --round "$round" \
    --reps ${REPS:-4} ${PROBE:+--no-profile} --out "$out/prefix.jsonl" >> "$out/client.log" 2>&1
  echo "$(date -Is) round $round $arm done; POSTs=$(grep -ac 'POST /v1/completions' "$log")" >> "$out/order.log"
  docker stop "qsa-e2e-p38$arm-$port" >/dev/null 2>&1 || true
  wait $spid 2>/dev/null || true
  round=$((round + 1))
done
