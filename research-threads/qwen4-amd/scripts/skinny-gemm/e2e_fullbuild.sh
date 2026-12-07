#!/usr/bin/env bash
# e2e_fullbuild.sh OUT_DIR -- run inside `gpu-lease run -n 1`. Timed A/B of two full vLLM builds (source
# trees built in place with `setup.py build_ext --inplace`, PYTORCH_ROCM_ARCH=gfx942) on the official FP8:
# A = upstream main (SRC_A), B = the same commit plus the wvSplitK change (SRC_B). Each tree is mounted
# read-only and put first on PYTHONPATH, so the server runs that tree's Python and native extensions;
# the image only supplies the toolchain and dependencies. One server at a time; per rep the arm order
# alternates (A B, B A, A B). MTP off; bench c=1 and c=8; AITER on and off.
# Env: MODEL_O, SRC_A, SRC_B, PYDEPS (extra site dir, may be empty), REPS (default 3).
set -euo pipefail
out=$1; here=$(cd "$(dirname "$0")" && pwd); grade=$here/../grade
: "${MODEL_O:?}" "${SRC_A:?}" "${SRC_B:?}" "${PYDEPS:?}" "${GPU_DOCKER_ARGS:?}"
export TOKENIZER_DIR=$MODEL_O
mkdir -p "$out"
"$grade/bus_check.sh" | tee -a "$out/meta"
for arm in A B; do
  src=SRC_$arm
  echo "{\"arm\":\"$arm\",\"commit\":\"$(git -C "${!src}" rev-parse --short=12 HEAD)\",\"dirty_sha256\":\"$(git -C "${!src}" diff | sha256sum | cut -c1-16)\",\"rocm_C_sha256\":\"$(sha256sum "${!src}/vllm/_rocm_C.abi3.so" | cut -c1-16)\"}" >>"$out/meta"
done
port=8402
serve=$(mktemp); trap 'rm -f "$serve"; docker logs e2e-fb >"$out/server-last.log" 2>&1 || true; docker rm -f e2e-fb >/dev/null 2>&1 || true' EXIT
# serve_arm.sh with the image entrypoint replaced by the mounted tree's CLI
sed 's#"\$image" /model#"$image" -m vllm.entrypoints.cli.main serve /model#' "$grade/serve_arm.sh" >"$serve"
chmod +x "$serve"
for aiter in 1 0; do
  for rep in $(seq 0 $(( ${REPS:-3} - 1 ))); do
    order=(A B); (( rep % 2 )) && order=(B A)
    for arm in "${order[@]}"; do
      src=SRC_$arm
      export ARM_ENV="-v ${!src}:/build:ro -v $PYDEPS:/pydeps:ro -e PYTHONPATH=/build:/pydeps -e VLLM_ROCM_USE_AITER=$aiter --entrypoint python3"
      "$serve" e2e-fb $port "$MODEL_O" --max-num-seqs 32
      tag=aiter$aiter-$arm-r$rep
      echo "{\"aiter\":$aiter,\"rep\":$rep,\"arm\":\"$arm\",\"start\":\"$(date -Is)\"}" >>"$out/meta"
      for c in 1 8; do
        np=32; [[ $c == 8 ]] && np=64
        "$grade/bench_one.sh" $port "$out/warm" "$tag-c$c" "$c" 8 99
        "$grade/bench_one.sh" $port "$out" "$tag-c$c" "$c" "$np" "$rep"
      done
      docker logs e2e-fb >"$out/server-$tag.log" 2>&1 || true
      docker rm -f e2e-fb >/dev/null
    done
  done
done
echo "{\"end\":\"$(date -Is)\"}" >>"$out/meta"
