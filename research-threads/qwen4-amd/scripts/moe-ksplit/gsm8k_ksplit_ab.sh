#!/usr/bin/env bash
# gsm8k_ksplit_ab.sh OUT_DIR MODEL_DIR RULE_FILE -- under `gpu-lease run -n 1`. Task #46, not timed.
# lm_eval gsm8k 5-shot, all 1319, greedy, local-completions, num_concurrent 16, one server at a time on one GPU,
# VLLM_ROCM_USE_AITER=1. Arm `main`: the image's AITER as shipped. Arm `branch`: the image's aiter/fused_moe.py replaced by
# RULE_FILE (the image's file with aiter#9383's gfx942 get_ksplit rule ported; fused_moe-branchrule-on-image.diff).
# ORDER (default "main branch"). Port 18961, containers kc46-gsm-<arm>-<i> (unique to this job).
# lm_eval sample logs hold text and stay in OUT_DIR, outside the repository.
set -euo pipefail
out=$1; model=$2; rule=$3; here=$(cd "$(dirname "$0")" && pwd); g="$here/../grade"
port=18961; mkdir -p "$out"
"$g/bus_check.sh" | sed 's/ 0000:.*//' >> "$out/meta"
extra=(--gpu-memory-utilization 0.85 --max-num-seqs 32)
i=0
for arm in ${ORDER:-main branch}; do
  name=kc46-gsm-$arm-$i
  env="-e VLLM_ROCM_USE_AITER=1"
  [[ $arm == branch ]] && env="$env -v $(readlink -f "$rule"):/usr/local/lib/python3.14/dist-packages/aiter/fused_moe.py:ro"
  trap "docker logs $name >'$out/server-$i-$arm.log' 2>&1 || true; docker rm -f $name >/dev/null 2>&1 || true" EXIT
  ARM_ENV="$env" "$g/serve_arm.sh" "$name" "$port" "$model" "${extra[@]}"
  echo "{\"i\":$i,\"arm\":\"$arm\",\"env\":\"$env\",\"start\":\"$(date -Is)\"}" >> "$out/meta"
  uvx --offline --from 'lm-eval[api]==0.4.13' lm_eval --model local-completions \
      --model_args "model=qwen4,base_url=http://localhost:$port/v1/completions,num_concurrent=16,max_retries=3,tokenized_requests=False,tokenizer_backend=None,timeout=600" \
      --tasks gsm8k --num_fewshot 5 --batch_size 1 --seed 0 \
      --output_path "$out/gsm8k-$i-$arm" --log_samples > "$out/gsm8k-$i-$arm.log" 2>&1 || echo "gsm8k $arm failed" >&2
  docker logs "$name" > "$out/server-$i-$arm.log" 2>&1 || true
  echo "{\"i\":$i,\"arm\":\"$arm\",\"end\":\"$(date -Is)\",\"posts\":$(grep -ac 'POST /v1/completions' "$out/server-$i-$arm.log")}" >> "$out/meta"
  docker rm -f "$name" >/dev/null
  i=$((i + 1))
done
trap - EXIT
