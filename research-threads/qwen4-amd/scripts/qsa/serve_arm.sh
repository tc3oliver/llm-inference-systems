#!/usr/bin/env bash
# Serve Qwen4-35B-A3B-FP8 with an FP8 QSA indexer cache on exactly one leased GPU.
#
#   serve_arm.sh <label> <port> <model-dir> <ext-mounts-file> <overlay.py|none> [vllm args]
#
# Both arms: the image, the vLLM C++ extensions rebuilt for gfx942 (read from <ext-mounts-file>,
# a line of `-v host.so:image.so:ro` mounts, empty for an image that already has them), indexer_kv_dtype fp8, VLLM_ROCM_USE_AITER unset.
# With an overlay, that file replaces vllm/models/qwen4_exp/amd/ops/qsa.py (the patched arm: the
# image's file plus the one-line `_use_aiter_mqa` change); `none` serves the image's file (the
# base arm). Nothing else differs between arms.
# Optional: SERVE_ENV (space-separated NAME=VALUE pairs) and EXTRA_OVERLAYS (space-separated
# host.py=module/path/under/vllm pairs) for the prefill prototype arms, and SERVE_DOCKER_ARGS
# (extra docker run arguments, e.g. AITER file mounts and PYTHONPATH, applied to every arm).
# The container gets /dev/kfd and only the leased GPU's render node.
set -euo pipefail
arm=${1:?arm}; port=${2:?port}; model=${3:?model}; ext=${4:?ext mounts}; overlay=${5:?overlay}
shift 5
image=${IMAGE:-vllm/vllm-openai-rocm:qwen4}
idx=${HIP_VISIBLE_DEVICES:?run under a one-GPU lease}
[[ "$idx" =~ ^[0-9]+$ ]] || { echo "expected one GPU index, got '$idx'" >&2; exit 2; }
bdf=$(amd-smi list | awk -v g="GPU: $idx" '$0==g{f=1;next} f&&/BDF:/{print $2; exit}')
render=""
for r in /sys/class/drm/renderD*; do
  [[ "$(basename "$(readlink -f "$r/device")")" == "$bdf" ]] && render=/dev/dri/$(basename "$r")
done
[[ -n "$render" ]] || { echo "no render node for GPU $idx ($bdf)" >&2; exit 2; }
echo "arm=$arm GPU $idx render=$render" >&2

pkg=$(docker run --rm --network none --entrypoint python3 "$image" -c \
  'import importlib.util as u, os; print(os.path.dirname(u.find_spec("vllm").origin))')
read -r -a mounts < "$ext" || true   # an empty file: no extension mounts
[[ "$overlay" != none ]] && mounts+=(-v "$(readlink -f "$overlay")":"$pkg"/models/qwen4_exp/amd/ops/qsa.py:ro)
for kv in ${SERVE_ENV:-}; do mounts+=(-e "$kv"); done
for pair in ${EXTRA_OVERLAYS:-}; do
  mounts+=(-v "$(readlink -f "${pair%%=*}")":"$pkg/${pair#*=}":ro)
done
read -r -a extra <<< "${SERVE_DOCKER_ARGS:-}" || true
mounts+=("${extra[@]}")

exec docker run --rm --name "qsa-e2e-$arm-$port" --ipc host --shm-size 16g --memory 160g \
  --device /dev/kfd --device "$render" --group-add video -p 127.0.0.1:"$port":8000 \
  -e HF_HUB_OFFLINE=1 "${mounts[@]}" -v "$model":/model:ro \
  "$image" /model --served-model-name qwen4 --port 8000 --trust-remote-code \
  --attention-config '{"indexer_kv_dtype": "fp8"}' "$@"
