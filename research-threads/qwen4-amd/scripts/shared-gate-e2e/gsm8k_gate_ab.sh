#!/usr/bin/env bash
# gsm8k_gate_ab.sh OUT_DIR MODEL_DIR FILES_DIR PROBE_FILE -- under `gpu-lease run -n 1`. Task #55, not timed.
# lm_eval 0.4.13 gsm8k 5-shot, all 1319, greedy, local-completions (no chat template, so no thinking), num_concurrent 16.
# Server: the recipe MI300X command with MTP3 on the nightly image (as ab_gate.sh mtp3), one at a time, order
# stock patched patched stock. Port 18976, containers sg55-gsm-<arm>-<i>. Sample logs (text) stay in OUT_DIR.
set -euo pipefail
out=$1; model=$2; files=$3; probe=$4
here=$(cd "$(dirname "$0")" && pwd); g="$here/../grade"
IMAGE=vllm/vllm-openai-rocm:nightly-899943466f2da961fc8b31da38a951547966b749
: "${GPU_DOCKER_ARGS:?run under gpu-lease}"
port=18976; mkdir -p "$out"
"$g/bus_check.sh" | sed 's/ 0000:.*//' >> "$out/meta"
i=0
for arm in stock patched patched stock; do
  ctr=sg55-gsm-$arm-$i
  mounts="-v $(readlink -f "$probe"):/sgprobe/sitecustomize.py:ro"
  if [[ $arm == patched ]]; then
    P=/usr/local/lib/python3.14/dist-packages/vllm/model_executor
    mounts="$mounts -v $files/qwen3_moe.patched.py:$P/models/qwen3_moe.py:ro -v $files/shared_expert_gate.py:$P/layers/fused_moe/shared_expert_gate.py:ro"
  fi
  trap "docker logs $ctr > '$out/server-$i-$arm.log' 2>&1 || true; docker rm -f $ctr >/dev/null 2>&1 || true" EXIT
  if curl -sf "http://localhost:$port/health" >/dev/null; then echo "PORT BUSY $port" >&2; exit 7; fi
  mkdir -p "$out/cache-$arm"
  docker run -d --name "$ctr" $GPU_DOCKER_ARGS --group-add video --ipc host --shm-size 16g --network host --memory 160g \
    -e HF_HUB_OFFLINE=1 -e VLLM_ROCM_USE_AITER=1 -e VLLM_USE_RUST_FRONTEND=1 -e SGPROBE=1 -e PYTHONPATH=/sgprobe $mounts \
    -v "$out/cache-$arm":/root/.cache -v "$model":/model:ro "$IMAGE" /model --served-model-name qwen4 --port $port \
    --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto --enable-auto-tool-choice \
    --tool-call-parser qwen4 --reasoning-parser qwen4 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}' > /dev/null
  for _ in $(seq 1 180); do
    curl -sf "http://localhost:$port/health" >/dev/null && break
    docker ps --format '{{.Names}}' | grep -qx "$ctr" || { echo "DIED $ctr" >&2; exit 4; }
    sleep 5
  done
  echo "{\"i\":$i,\"arm\":\"$arm\",\"start\":\"$(date -Is)\"}" >> "$out/meta"
  uvx --offline --from 'lm-eval[api]==0.4.13' lm_eval --model local-completions \
      --model_args "model=qwen4,base_url=http://localhost:$port/v1/completions,num_concurrent=16,max_retries=3,tokenized_requests=False,tokenizer_backend=None,timeout=600" \
      --tasks gsm8k --num_fewshot 5 --batch_size 1 --seed 0 \
      --output_path "$out/gsm8k-$i-$arm" --log_samples > "$out/gsm8k-$i-$arm.log" 2>&1 || echo "gsm8k $arm failed" >&2
  docker logs "$ctr" > "$out/server-$i-$arm.log" 2>&1 || true
  n=$(sed 's/\x1b\[[0-9;]*m//g' "$out/server-$i-$arm.log" | grep -c 'method=POST uri="/v1/completions"' || true)
  echo "{\"i\":$i,\"arm\":\"$arm\",\"end\":\"$(date -Is)\",\"posts\":$n}" >> "$out/meta"
  docker rm -f "$ctr" >/dev/null
  i=$((i + 1))
done
trap - EXIT
