#!/bin/bash
# usage: gpu-lease run -n 1 -- tools/quant_kl/run_vllm_docker.sh <quant_kl args...>
# Runs `python -m tools.quant_kl <args>` in the vLLM ROCm image on exactly the
# leased GPU: gpu-lease exports GPU_DOCKER_ARGS (--device nodes for those GPUs).
# Do not pass HIP_VISIBLE_DEVICES with all of /dev/dri: its index is not the
# lease index on this host, so the container can land on someone else's GPU.
# Env: MODELS_DIR, optional MODELS_DIR2 (both mounted read-only at the same path), KL_OUT (mounted at /out), VLLM_IMAGE.
set -euo pipefail
: "${GPU_DOCKER_ARGS:?run under gpu-lease}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
exec docker run --rm --ipc=host --shm-size 16g --network host \
  $GPU_DOCKER_ARGS --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work ${KL_DOCKER_EXTRA:-} \
  -v "$MODELS_DIR":"$MODELS_DIR":ro -v "${MODELS_DIR2:-$MODELS_DIR}":"${MODELS_DIR2:-$MODELS_DIR}":ro -v "$REPO":/work:ro -v "$KL_OUT":/out \
  -w /work --entrypoint python3 "${VLLM_IMAGE:-vllm/vllm-openai-rocm:qwen4-gfx942}" -m tools.quant_kl "$@"
