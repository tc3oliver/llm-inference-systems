#!/usr/bin/env bash
# Run one QSA microbenchmark script in the ROCm vLLM image on exactly one GPU.
#
#   gpu-lease run -n 1 -- research-threads/qwen4-amd/scripts/qsa/run_bench.sh <script.py> <out-dir> [overlay.py] [-- script args]
#
# The container gets /dev/kfd and only the render node of the leased GPU (found through its PCI
# address), so it cannot open any other GPU. With an overlay, that file replaces the image's
# vllm/models/qwen4_exp/amd/ops/qsa.py read-only; nothing else in the image changes.
set -euo pipefail
script=${1:?script}; out=${2:?out dir}; shift 2
overlay=""
if [[ $# -gt 0 && "$1" != "--" ]]; then overlay=$1; shift; fi
[[ $# -gt 0 && "$1" == "--" ]] && shift
image=${IMAGE:-vllm/vllm-openai-rocm:qwen4}
idx=${HIP_VISIBLE_DEVICES:?run under a one-GPU lease}
[[ "$idx" =~ ^[0-9]+$ ]] || { echo "expected one GPU index, got '$idx'" >&2; exit 2; }

bdf=$(amd-smi list | awk -v g="GPU: $idx" '$0==g{f=1;next} f&&/BDF:/{print $2; exit}')
render=""
for r in /sys/class/drm/renderD*; do
  [[ "$(basename "$(readlink -f "$r/device")")" == "$bdf" ]] && render=/dev/dri/$(basename "$r")
done
[[ -n "$render" ]] || { echo "no render node for GPU $idx ($bdf)" >&2; exit 2; }
echo "GPU $idx bdf=$bdf render=$render" >&2

here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
mounts=(-v "$here":/scripts:ro -v "$(cd "$out" && pwd)":/out)
if [[ -n "$overlay" ]]; then
  pkg=$(docker run --rm --network none --entrypoint python3 "$image" -c \
    'import importlib.util as u, os; print(os.path.dirname(u.find_spec("vllm").origin))')
  mounts+=(-v "$(readlink -f "$overlay")":"$pkg"/models/qwen4_exp/amd/ops/qsa.py:ro)
fi
docker run --rm --device /dev/kfd --device "$render" --group-add video \
  --ipc host --shm-size 16g --memory 96g --network none \
  -e HF_HUB_OFFLINE=1 -e EXPECT_BDF="$bdf" -e IMAGE_ID="$(docker image inspect -f "{{.Id}}" "$image" | cut -c8-19)" ${EXTRA_ENV:-} \
  "${mounts[@]}" --entrypoint python3 "$image" "/scripts/$(basename "$script")" "$@"
