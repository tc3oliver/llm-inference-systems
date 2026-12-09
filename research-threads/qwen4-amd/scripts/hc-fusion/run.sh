#!/usr/bin/env bash
# run.sh SCRIPT [args] -- run one of the python scripts in this directory inside the gfx942 vLLM image on the leased GPU.
# Under `gpu-lease run -n 1 -- ...` so GPU_DOCKER_ARGS is set. Build the kernel first:
#   docker run --rm --entrypoint bash -v "$PWD":/w <image> -c 'cd /w && hipcc -O3 --offload-arch=gfx942 -shared -fPIC hc_fused.hip -o libhc_fused.so'
# Env: IMAGE (default vllm/vllm-openai-rocm:qwen4-gfx942), HC_DIR (this directory), MS (token counts for hc_bench, default 1,2,4)
set -euo pipefail
HC_DIR=${HC_DIR:-$(cd "$(dirname "$0")" && pwd)}
exec docker run --rm --ipc=host --network host $GPU_DOCKER_ARGS --group-add video --security-opt seccomp=unconfined \
  -e PYTHONDONTWRITEBYTECODE=1 -e MS="${MS:-1,2,4}" -e HC_FUSED_SO=/w/libhc_fused.so -v "$HC_DIR":/w \
  --entrypoint python3 "${IMAGE:-vllm/vllm-openai-rocm:qwen4-gfx942}" /w/"$1" "${@:2}"
