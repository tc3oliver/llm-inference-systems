#!/bin/bash
# abab.sh OUT ; run under a one-GPU lease that exports GPU_DOCKER_ARGS. Env: LAB (holds cache/ and data/nat.jsonl), MODEL (checkpoint dir),
# IMAGE (nightly image), PORT (default 8671). A = recipe MTP3, B = recipe with MTP off; A B A B A B, one server at a time.
set -euo pipefail
: "${LAB:?}" "${MODEL:?}" "${IMAGE:?}" "${GPU_DOCKER_ARGS:?}"
OUT=$1; mkdir -p $OUT; PORT=${PORT:-8671}; CTR=recipe-prof-abab
SPEC='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}'
trap 'docker rm -f $CTR >/dev/null 2>&1 || true' EXIT
metric() { curl -s localhost:$PORT/metrics | awk '/^vllm:request_success_total/ {s+=$NF} END {print s+0}'; }
i=0
for arm in A B A B A B; do
  ARGS=(--trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4)
  [ $arm = A ] && ARGS+=(--speculative-config "$SPEC")
  curl -sf localhost:$PORT/health >/dev/null && { echo "PORT BUSY" >&2; exit 7; }
  docker rm -f $CTR >/dev/null 2>&1 || true
  docker run -d --name $CTR $GPU_DOCKER_ARGS --group-add video --ipc host --shm-size 16g --network host --memory 160g \
    -e HF_HUB_OFFLINE=1 -e VLLM_ROCM_USE_AITER=1 -e VLLM_USE_RUST_FRONTEND=1 -v $LAB/cache:/root/.cache -v $MODEL:/model:ro -v $LAB/data:/d:ro -v $OUT:/r \
    --entrypoint vllm $IMAGE serve /model --served-model-name qwen4 --port $PORT "${ARGS[@]}" >/dev/null
  for t in $(seq 1 120); do curl -sf localhost:$PORT/health >/dev/null && break; docker ps --format '{{.Names}}' | grep -qx $CTR || { echo DIED >&2; docker logs $CTR 2>&1 | tail -30 >&2; exit 4; }; sleep 10; done
  for ds in nat rand; do
    for c in 1 8; do
      np=32; [ $c = 8 ] && np=64
      if [ $ds = nat ]; then DS="--dataset-name custom --dataset-path /d/nat.jsonl --custom-output-len 256 --skip-chat-template"; else DS="--dataset-name random --random-input-len 1024 --random-output-len 256"; fi
      n0=$(metric)
      docker exec $CTR vllm bench serve --backend vllm --base-url http://localhost:$PORT --model qwen4 --tokenizer /model --trust-remote-code $DS --seed $((i/2)) --ignore-eos \
        --num-prompts $np --max-concurrency $c --num-warmups 2 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result --result-dir /r --result-filename $arm-$ds-c$c-r$i.json > $OUT/$arm-$ds-c$c-r$i.log 2>&1 || echo "BENCHFAIL $arm $ds $c" | tee -a $OUT/abab.meta
      got=$(( $(metric) - n0 ))
      echo "cell $arm $ds c$c r$i requests=$got expected=$((np+2))" | tee -a $OUT/abab.meta
    done
  done
  docker logs $CTR > $OUT/server-$arm-r$i.log 2>&1 || true
  docker rm -f $CTR >/dev/null 2>&1 || true
  i=$((i+1))
done
echo done >> $OUT/abab.meta
