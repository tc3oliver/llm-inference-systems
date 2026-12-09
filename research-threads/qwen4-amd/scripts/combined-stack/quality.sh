#!/usr/bin/env bash
# quality.sh OUT_DIR -- run inside `gpu-lease run -n 1`. Quality of combined-stack arm 3 against arm 1, one at a time.
#   KL: tools/quant_kl vllm-score, max_num_seqs 1, against the official FP8 reference cache REF (same instrument as
#       quality-instrument.md), arm 1 then arm 3.
#   GSM8K: repo harness evals.run, n=400 seed 0, thinking off, max 1024 tokens (as F27), arm 1 then arm 3.
# Arms as in stack_ab.sh: 1 = official, upstream main tree, AITER on; 3 = variant S, branch tree, AITER on + fusion.
# Env: MODEL_O, MODEL_S, SRC_MAIN, SRC_PR, PYDEPS, REF (reference cache dir), EVAL_PY (python with httpx).
set -euo pipefail
out=$1; here=$(cd "$(dirname "$0")" && pwd); grade=$here/../grade; repo=$(cd "$here/../../../.." && pwd)
: "${MODEL_O:?}" "${MODEL_S:?}" "${SRC_MAIN:?}" "${SRC_PR:?}" "${PYDEPS:?}" "${REF:?}" "${EVAL_PY:?}" "${GPU_DOCKER_ARGS:?}"
image=vllm/vllm-openai-rocm:qwen4-gfx942
mkdir -p "$out"; out=$(cd "$out" && pwd)
"$grade/bus_check.sh" | sed 's/ 0000:.*//' | tee -a "$out/meta"
serve=$(mktemp)
trap 'rm -f "$serve"; docker rm -f stack-q >/dev/null 2>&1 || true' EXIT
sed 's#"\$image" /model#"$image" -m vllm.entrypoints.cli.main serve /model#' "$grade/serve_arm.sh" >"$serve"; chmod +x "$serve"
arm_cfg() {
  case $1 in
    1) src=$SRC_MAIN; model=$MODEL_O; env="-e VLLM_ROCM_USE_AITER=1" ;;
    3) src=$SRC_PR; model=$MODEL_S; env="-e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1" ;;
  esac
}
for arm in 1 3; do
  arm_cfg $arm
  echo "{\"step\":\"kl\",\"arm\":$arm,\"tree\":\"$(git -C "$src" rev-parse --short=12 HEAD)\",\"env\":\"$env\",\"start\":\"$(date -Is)\"}" >>"$out/meta"
  docker run --rm --ipc=host --shm-size 16g --network none $GPU_DOCKER_ARGS --group-add video \
    -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work:/build:/pydeps $env \
    -v "$model":/model:ro -v "$REF":/ref:ro -v "$repo":/work:ro -v "$src":/build:ro -v "$PYDEPS":/pydeps:ro -v "$out":/out \
    -w /work --entrypoint python3 "$image" -m tools.quant_kl vllm-score --model /model --cache /ref \
    --max-num-seqs 1 --out-file /out/kl.jsonl --label "arm$arm" >"$out/kl-arm$arm.log" 2>&1
done
extra=(--gpu-memory-utilization 0.85 --max-num-seqs 32 --tool-call-parser qwen4 --reasoning-parser qwen4 --enable-auto-tool-choice)
for arm in 1 3; do
  arm_cfg $arm
  ARM_ENV="-v $src:/build:ro -v $PYDEPS:/pydeps:ro -e PYTHONPATH=/build:/pydeps $env --entrypoint python3" \
    "$serve" stack-q 8405 "$model" "${extra[@]}"
  echo "{\"step\":\"gsm8k\",\"arm\":$arm,\"tree\":\"$(git -C "$src" rev-parse --short=12 HEAD)\",\"env\":\"$env\",\"start\":\"$(date -Is)\"}" >>"$out/meta"
  ( cd "$repo" && "$EVAL_PY" -m evals.run --base-url http://localhost:8405/v1 --model qwen4 --tasks gsm8k --n 400 --seed 0 \
      --no-thinking --max-tokens 1024 --out "$out/gsm8k-arm$arm.jsonl" >"$out/gsm8k-arm$arm.log" 2>&1 ) || echo "gsm8k arm$arm failed" >&2
  docker logs stack-q >"$out/server-q-arm$arm.log" 2>&1 || true
  docker rm -f stack-q >/dev/null
done
echo "{\"end\":\"$(date -Is)\"}" >>"$out/meta"
