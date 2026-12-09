#!/bin/bash
# realw_ab.sh WORK MODEL_DIR AITER_WORKTREE MAIN_FILES -- under `gpu-lease run -n 1`. Task #46.
# ABAB x2: A = AITER branch worktree (aiter#9383 at 66783dfc8 on main f3f7f029a, JIT-built, on PYTHONPATH),
# B = the same build with main's aiter/fused_moe.py and aiter/moev2/segments/defaults.py (MAIN_FILES/fused_moe.main.py,
# defaults.main.py) mounted over it. WORK holds realw_compare.py and acts.pt (from capture.sh); outputs to WORK/out.
set -uo pipefail
X=${1:?}; model=${2:?}; B=${3:?}; F=${4:?}
MAINOV="-v $F/fused_moe.main.py:/aiter/aiter/fused_moe.py:ro -v $F/defaults.main.py:/aiter/aiter/moev2/segments/defaults.py:ro"
mkdir -p "$X/out"; chmod 777 "$X/out"
for r in 0 1; do for arm in branch main; do
  ov=""; [[ $arm == main ]] && ov=$MAINOV
  docker run --rm --name kc46-realw-$arm-$r $GPU_DOCKER_ARGS --group-add video --ipc host --memory 160g -e PYTHONDONTWRITEBYTECODE=1 \
    -e PYTHONPATH=/aiter -v "$B":/aiter $ov -v "$model":/model:ro -v "$X":/x \
    --entrypoint python3 vllm/vllm-openai-rocm:qwen4-gfx942 /x/realw_compare.py /x/out/realw-$arm-r$r.pt $arm-r$r > "$X/realw-$arm-r$r.log" 2>&1
  echo "$(date -Is) $arm r$r rc=$?" >> "$X/realw.order"
done; done
