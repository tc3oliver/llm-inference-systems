#!/usr/bin/env bash
# kl_pair.sh OUT_DIR REF_CACHE_DIR -- run inside `gpu-lease run -n 1`.
# Scores trunk A, then the official FP8 again (the floor), against one FP8 reference cache,
# back to back on the same leased GPU, with tools/quant_kl vllm-score at max_num_seqs 1.
# Env: MODEL_A, MODEL_O, REPO, IMAGE.
set -euo pipefail
out=$1; ref=$2; here=$(cd "$(dirname "$0")" && pwd)
: "${MODEL_A:?}" "${MODEL_O:?}" "${REPO:?}" "${GPU_DOCKER_ARGS:?}"
image=${IMAGE:-vllm/vllm-openai-rocm:qwen4-gfx942}
mkdir -p "$out"
"$here/bus_check.sh" | tee -a "$out/meta"
for arm in A O; do
  model=$MODEL_A; [[ $arm == O ]] && model=$MODEL_O
  echo "{\"arm\":\"$arm\",\"start\":\"$(date -Is)\"}" >>"$out/meta"
  docker run --rm --ipc=host --shm-size 16g --network none $GPU_DOCKER_ARGS --group-add video \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work \
    -v "$model":/model:ro -v "$ref":/ref:ro -v "$REPO":/work:ro -v "$(cd "$out" && pwd)":/out \
    -w /work --entrypoint python3 "$image" -m tools.quant_kl vllm-score --model /model --cache /ref \
    --max-num-seqs 1 --out-file /out/scores.jsonl --label "$arm" >"$out/score-$arm.log" 2>&1
  echo "{\"arm\":\"$arm\",\"end\":\"$(date -Is)\"}" >>"$out/meta"
done
