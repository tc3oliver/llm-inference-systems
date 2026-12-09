#!/usr/bin/env bash
# gsm8k_serial.sh OUT_DIR -- run inside `gpu-lease run -n 1`. Not timed.
# lm_eval gsm8k 5-shot, all 1319, greedy, local-completions; one arm served at a time (O, then A).
# Two co-resident servers under concurrent batched load hung both engines on gfx942 (see fp8-trunk.md),
# so this script never has two servers taking traffic at once.
# Env: MODEL_A, MODEL_O, UV_CACHE_DIR. lm_eval sample logs hold text and stay in OUT_DIR, outside the repo.
set -euo pipefail
out=$1; here=$(cd "$(dirname "$0")" && pwd)
: "${MODEL_A:?}" "${MODEL_O:?}"
mkdir -p "$out"
"$here/bus_check.sh" | tee -a "$out/meta"
export ARM_ENV=""
extra=(--gpu-memory-utilization 0.85 --max-num-seqs 32)
trap 'docker logs eval-1 >"$out/server-last.log" 2>&1 || true; docker rm -f eval-1 >/dev/null 2>&1 || true' EXIT
for arm in O A; do
  model=$MODEL_O; [[ $arm == A ]] && model=$MODEL_A
  "$here/serve_arm.sh" eval-1 8301 "$model" "${extra[@]}"
  echo "{\"arm\":\"$arm\",\"extra\":\"${extra[*]}\",\"start\":\"$(date -Is)\"}" >>"$out/meta"
  uvx --offline --from 'lm-eval[api]==0.4.13' lm_eval --model local-completions \
      --model_args "model=qwen4,base_url=http://localhost:8301/v1/completions,num_concurrent=16,max_retries=3,tokenized_requests=False,tokenizer_backend=None,timeout=600" \
      --tasks gsm8k --num_fewshot 5 --batch_size 1 --seed 0 \
      --output_path "$out/gsm8k-$arm" --log_samples >"$out/gsm8k-$arm.log" 2>&1 || echo "gsm8k $arm failed" >&2
  echo "{\"arm\":\"$arm\",\"end\":\"$(date -Is)\"}" >>"$out/meta"
  docker logs eval-1 >"$out/server-$arm.log" 2>&1 || true
  docker rm -f eval-1 >/dev/null
done
