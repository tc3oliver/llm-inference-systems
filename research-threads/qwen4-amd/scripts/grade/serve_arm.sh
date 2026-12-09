#!/usr/bin/env bash
# serve_arm.sh NAME PORT MODEL_DIR [vllm serve args...] -> detached container NAME on the leased GPU.
# Env: GPU_DOCKER_ARGS (from gpu-lease), IMAGE, ARM_ENV (extra docker -e flags), LOG_DIR.
set -euo pipefail
name=$1; port=$2; model=$3; shift 3
image=${IMAGE:-vllm/vllm-openai-rocm:qwen4-gfx942}
: "${GPU_DOCKER_ARGS:?run under gpu-lease}"
docker rm -f "$name" >/dev/null 2>&1 || true
docker run -d --name "$name" $GPU_DOCKER_ARGS --group-add video --ipc host --shm-size 16g \
  --network host --memory 160g -e HF_HUB_OFFLINE=1 ${ARM_ENV:-} \
  -v "$model":/model:ro "$image" /model --served-model-name qwen4 --port "$port" \
  --trust-remote-code --max-model-len 16384 --seed 0 "$@" >/dev/null
for i in $(seq 1 120); do
  curl -sf "http://localhost:$port/health" >/dev/null && { echo "READY $name $port"; exit 0; }
  docker ps --format '{{.Names}}' | grep -qx "$name" || { echo "DIED $name" >&2; docker logs "$name" 2>&1 | tail -40 >&2; exit 4; }
  sleep 10
done
echo "TIMEOUT $name" >&2; exit 5
