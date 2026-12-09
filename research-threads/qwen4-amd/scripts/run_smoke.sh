#!/usr/bin/env bash
# Run smoke_fp8_trunk.py in the ROCm vLLM image on exactly one GPU.
#
# Meant to be called under a GPU lease that exports HIP_VISIBLE_DEVICES with one index, e.g.
#   gpu-lease run -n 1 -- research-threads/qwen4-amd/scripts/run_smoke.sh <model-dir> <log-file>
# The container gets /dev/kfd and only the render node of that GPU (found through its PCI address),
# so it cannot open any other GPU. HIP_VISIBLE_DEVICES is not passed inside.
set -euo pipefail
model=${1:?model dir}
log=${2:?log file}
image=${IMAGE:-vllm/vllm-openai-rocm:qwen4}
# SMOKE_MOUNTS: file holding extra docker -v flags, e.g. the gfx942 rebuild of vLLM's C extensions
#   (the stock image's _C/_rocm_C/_moe_C fail on gfx942 with "invalid kernel file").
# SMOKE_ARGS: extra smoke_fp8_trunk.py flags (e.g. --eager).
# Extra docker -e flags, e.g. SMOKE_ENV="-e VLLM_ROCM_USE_AITER=1" (unquoted on purpose).
idx=${HIP_VISIBLE_DEVICES:?run under a one-GPU lease}
[[ "$idx" =~ ^[0-9]+$ ]] || { echo "expected one GPU index, got '$idx'" >&2; exit 2; }

bdf=$(amd-smi list | awk -v g="GPU: $idx" '$0==g{f=1;next} f&&/BDF:/{print $2; exit}')
render=""
for r in /sys/class/drm/renderD*; do
  [[ "$(basename "$(readlink -f "$r/device")")" == "$bdf" ]] && render=/dev/dri/$(basename "$r")
done
[[ -n "$render" ]] || { echo "no render node for GPU $idx ($bdf)" >&2; exit 2; }
echo "GPU $idx bdf=$bdf render=$render" | tee "$log"

here=$(cd "$(dirname "$0")" && pwd)
extra_mounts=""
[[ -n "${SMOKE_MOUNTS:-}" ]] && extra_mounts=$(cat "$SMOKE_MOUNTS") && echo "extra mounts from $(basename "$SMOKE_MOUNTS")" | tee -a "$log"
docker run --rm --name "smoke-fp8trunk-$(basename "$model")" \
  --device /dev/kfd --device "$render" --group-add video \
  --ipc host --shm-size 16g --memory 96g --network none \
  -e HF_HUB_OFFLINE=1 -e VLLM_ALLOW_INSECURE_SERIALIZATION=1 ${SMOKE_ENV:-} \
  -v "$model":/model:ro -v "$here":/scripts:ro $extra_mounts \
  --entrypoint python3 "$image" /scripts/smoke_fp8_trunk.py --model /model ${SMOKE_ARGS:-} 2>&1 | tee -a "$log"
