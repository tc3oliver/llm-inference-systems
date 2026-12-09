#!/bin/bash
# capture.sh WORK MODEL_DIR -- under `gpu-lease run -n 1`. Task #46: real MoE-input activations for layers 0/20/39.
# WORK must hold capture_acts.py and prompts.txt (16 short prompts written for this run, not kept here); writes WORK/acts.pt.
set -euo pipefail
X=${1:?work dir}; model=${2:?model dir}
docker run --rm --name kc46-capture $GPU_DOCKER_ARGS --group-add video --ipc host --shm-size 16g --memory 160g -e HF_HUB_OFFLINE=1 \
  -v "$model":/model:ro -v "$X":/x --entrypoint python3 vllm/vllm-openai-rocm:qwen4-gfx942 /x/capture_acts.py
