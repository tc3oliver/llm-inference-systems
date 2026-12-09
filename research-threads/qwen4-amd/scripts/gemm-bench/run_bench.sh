#!/usr/bin/env bash
# run_bench.sh OUT_DIR [skinny_gemm.py args...] -- run inside `gpu-lease run -n 1`.
set -euo pipefail
out=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
: "${GPU_DOCKER_ARGS:?run under gpu-lease}"
mkdir -p "$out"
docker run --rm --network none $GPU_DOCKER_ARGS --group-add video --ipc host --shm-size 8g --memory 64g \
  -e HF_HUB_OFFLINE=1 -v "$here":/bench:ro -v "$(cd "$out" && pwd)":/out \
  --entrypoint python3 "${IMAGE:-vllm/vllm-openai-rocm:qwen4-gfx942}" /bench/skinny_gemm.py --out /out/gemm.jsonl "$@"
