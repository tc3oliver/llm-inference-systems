#!/usr/bin/env bash
# stack_ab.sh OUT_DIR -- run inside `gpu-lease run -n 1`. Combined-stack timing on one GPU, one server at a time.
# Arms (all served from a full-build vLLM source tree mounted read-only and first on PYTHONPATH; the image supplies only
# the toolchain and dependencies):
#   0: official FP8, AITER off, tree SRC_MAIN        1: official FP8, AITER on, tree SRC_MAIN
#   2: official FP8, AITER on, tree SRC_PR           3: variant S, AITER on + shared-expert fusion, tree SRC_PR
# Rounds: arm order 0 1 2 3 / 3 2 1 0 / 0 1 2 3 (REPS rounds), fresh server per arm and round.
# MODE=mtp0: bench c in CONCS (default "1 8 32"); MODE=mtp3: MTP k=3, bench c=1.
# Env: MODEL_O, MODEL_S, SRC_MAIN, SRC_PR, PYDEPS, MODE, REPS (default 3), CONCS, PORT (default 8403).
set -euo pipefail
out=$1; here=$(cd "$(dirname "$0")" && pwd); grade=$here/../grade
: "${MODEL_O:?}" "${MODEL_S:?}" "${SRC_MAIN:?}" "${SRC_PR:?}" "${PYDEPS:?}" "${MODE:?}" "${GPU_DOCKER_ARGS:?}"
export TOKENIZER_DIR=$MODEL_O
port=${PORT:-8403}; name=stack-$MODE
mkdir -p "$out"
"$grade/bus_check.sh" | sed 's/ 0000:.*//' | tee -a "$out/meta"
for t in SRC_MAIN SRC_PR; do
  echo "{\"tree\":\"$t\",\"commit\":\"$(git -C "${!t}" rev-parse --short=12 HEAD)\",\"dirty_sha256\":\"$(git -C "${!t}" diff | sha256sum | cut -c1-16)\",\"rocm_C_sha256\":\"$(sha256sum "${!t}/vllm/_rocm_C.abi3.so" | cut -c1-16)\"}" >>"$out/meta"
done
serve=$(mktemp)
trap 'rm -f "$serve"; docker logs "$name" >"$out/server-last.log" 2>&1 || true; docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
sed 's#"\$image" /model#"$image" -m vllm.entrypoints.cli.main serve /model#' "$grade/serve_arm.sh" >"$serve"
chmod +x "$serve"
extra=(--max-num-seqs 64); concs=(${CONCS:-1 8 32})
if [[ $MODE == mtp3 ]]; then extra+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}'); concs=(1); fi
arm_cfg() {  # sets src model env for arm $1
  case $1 in
    0) src=$SRC_MAIN; model=$MODEL_O; env="-e VLLM_ROCM_USE_AITER=0" ;;
    1) src=$SRC_MAIN; model=$MODEL_O; env="-e VLLM_ROCM_USE_AITER=1" ;;
    2) src=$SRC_PR; model=$MODEL_O; env="-e VLLM_ROCM_USE_AITER=1" ;;
    3) src=$SRC_PR; model=$MODEL_S; env="-e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1" ;;
  esac
}
for rep in $(seq 0 $(( ${REPS:-3} - 1 ))); do
  order=(0 1 2 3); (( rep % 2 )) && order=(3 2 1 0)
  for arm in "${order[@]}"; do
    arm_cfg "$arm"
    export ARM_ENV="-v $src:/build:ro -v $PYDEPS:/pydeps:ro -e PYTHONPATH=/build:/pydeps $env --entrypoint python3"
    "$serve" "$name" "$port" "$model" "${extra[@]}"
    echo "{\"mode\":\"$MODE\",\"rep\":$rep,\"arm\":$arm,\"model\":\"$(basename "$model")\",\"env\":\"$env\",\"tree\":\"$(git -C "$src" rev-parse --short=12 HEAD)\",\"start\":\"$(date -Is)\"}" >>"$out/meta"
    for c in "${concs[@]}"; do
      np=32; [[ $c == 8 ]] && np=64; [[ $c == 32 ]] && np=128
      "$grade/bench_one.sh" "$port" "$out/warm" "$MODE-a$arm-c$c-r$rep" "$c" 16 99
      "$grade/bench_one.sh" "$port" "$out" "$MODE-a$arm-c$c-r$rep" "$c" "$np" "$rep"
    done
    docker logs "$name" >"$out/server-$MODE-a$arm-r$rep.log" 2>&1 || true
    docker rm -f "$name" >/dev/null
  done
done
echo "{\"end\":\"$(date -Is)\"}" >>"$out/meta"
