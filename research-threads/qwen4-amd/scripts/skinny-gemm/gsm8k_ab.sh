#!/usr/bin/env bash
# gsm8k_ab.sh OUT_DIR -- inside `gpu-lease run -n 1`. Quality guard for the skinny-GEMM overlay: lm_eval gsm8k
# 5-shot, all 1319, greedy, local-completions (num_concurrent 16), official FP8, overlay mounted in both arms,
# VLLM_Q4_SKINNY 0 (A) then 1 (B), one server at a time. Sample logs (text) stay in OUT_DIR, outside the repo.
# Env: MODEL_O, OVERLAY_UTILS, WVSK_DIR, UV_CACHE_DIR.
set -euo pipefail
out=$1; here=$(cd "$(dirname "$0")" && pwd); grade=$here/../grade
: "${MODEL_O:?}" "${OVERLAY_UTILS:?}" "${WVSK_DIR:?}"
mkdir -p "$out"; "$grade/bus_check.sh" | tee -a "$out/meta"
mounts="-v $OVERLAY_UTILS:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/utils.py:ro -v $WVSK_DIR:/wvsk:ro"
trap 'docker rm -f gsm-arm >/dev/null 2>&1 || true' EXIT
for arm in A B; do
  flag=0; [[ $arm == B ]] && flag=1
  export ARM_ENV="$mounts -e VLLM_ROCM_USE_AITER=1 -e VLLM_Q4_SKINNY=$flag"
  "$grade/serve_arm.sh" gsm-arm 8403 "$MODEL_O"
  uvx --offline --from 'lm-eval[api]==0.4.13' lm_eval --model local-completions \
    --model_args "model=qwen4,base_url=http://localhost:8403/v1/completions,num_concurrent=16,max_retries=3,tokenized_requests=False,tokenizer_backend=None,timeout=600" \
    --tasks gsm8k --num_fewshot 5 --batch_size 1 --seed 0 --output_path "$out/gsm8k-$arm" --log_samples >"$out/gsm8k-$arm.log" 2>&1
  docker rm -f gsm-arm >/dev/null
done
