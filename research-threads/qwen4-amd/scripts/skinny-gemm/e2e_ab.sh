#!/usr/bin/env bash
# e2e_ab.sh OUT_DIR -- run inside `gpu-lease run -n 1`. Timed A/B of the skinny-GEMM overlay on the official FP8.
# Both arms run the same image with the same overlay (utils.py + standalone wvSplitK build) mounted; only
# VLLM_Q4_SKINNY differs (A=0 off, B=1 on). One server at a time; per rep the arm order alternates (A B, B A, A B).
# Configs: mtp0 (bench c=1 and c=8) and mtp3 (MTP k=3; bench c=1 and c=2). AITER on in both arms.
# Env: MODEL_O, OVERLAY_UTILS (patched utils.py), WVSK_DIR (built extension dir), REPS (default 3).
set -euo pipefail
out=$1; here=$(cd "$(dirname "$0")" && pwd); grade=$here/../grade
: "${MODEL_O:?}" "${OVERLAY_UTILS:?}" "${WVSK_DIR:?}" "${GPU_DOCKER_ARGS:?}"
export TOKENIZER_DIR=$MODEL_O
mkdir -p "$out"
"$grade/bus_check.sh" | tee -a "$out/meta"
mounts="-v $OVERLAY_UTILS:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/utils.py:ro -v $WVSK_DIR:/wvsk:ro"
echo "{\"overlay_sha256\":\"$(sha256sum "$OVERLAY_UTILS" | cut -c1-16)\",\"ext_sha256\":\"$(sha256sum "$WVSK_DIR/wvsk_sweep.so" | cut -c1-16)\"}" >>"$out/meta"
port=8401
trap 'docker logs e2e-arm >"$out/server-last.log" 2>&1 || true; docker rm -f e2e-arm >/dev/null 2>&1 || true' EXIT
for cfg in mtp0 mtp3; do
  extra=(); concs=(1 8)
  if [[ $cfg == mtp3 ]]; then extra=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}'); concs=(1 2); fi
  for rep in $(seq 0 $(( ${REPS:-3} - 1 ))); do
    order=(A B); (( rep % 2 )) && order=(B A)
    for arm in "${order[@]}"; do
      flag=0; [[ $arm == B ]] && flag=1
      export ARM_ENV="$mounts -e VLLM_ROCM_USE_AITER=1 -e VLLM_Q4_SKINNY=$flag"
      "$grade/serve_arm.sh" e2e-arm $port "$MODEL_O" "${extra[@]}"
      echo "{\"cfg\":\"$cfg\",\"rep\":$rep,\"arm\":\"$arm\",\"flag\":$flag,\"start\":\"$(date -Is)\"}" >>"$out/meta"
      for c in "${concs[@]}"; do
        np=32; [[ $c == 8 ]] && np=64
        "$grade/bench_one.sh" $port "$out/warm" "$cfg-$arm-c$c-r$rep" "$c" 8 99
        "$grade/bench_one.sh" $port "$out" "$cfg-$arm-c$c-r$rep" "$c" "$np" "$rep"
      done
      docker logs e2e-arm >"$out/server-$cfg-$arm-r$rep.log" 2>&1 || true
      docker rm -f e2e-arm >/dev/null
    done
  done
done
echo "{\"end\":\"$(date -Is)\"}" >>"$out/meta"
