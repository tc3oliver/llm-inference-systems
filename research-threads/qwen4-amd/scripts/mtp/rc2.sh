#!/bin/bash
# usage: rc2.sh GPU PORT ; recipe-rendered MI300X command on the pinned nightly image. Runs ARM=rust (VLLM_USE_RUST_FRONTEND=1, as rendered) then ARM=python (control), same lease, one server at a time.
B=${WORK:?}; G=$1; PORT=$2; O=$B/recipe/rendered; mkdir -p $O
IMG=vllm/vllm-openai-rocm:nightly-899943466f2da961fc8b31da38a951547966b749
printf "%s" '--trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}' > $O/args.txt
cat > $O/inner.sh <<INNER
DEVS=\$(gpu-dev-args \$HIP_VISIBLE_DEVICES); echo gpu=\$HIP_VISIBLE_DEVICES > $O/gpu.txt
for ARM in rust python; do
  A=$O/\$ARM; mkdir -p \$A
  RUST=""; [ \$ARM = rust ] && RUST="-e VLLM_USE_RUST_FRONTEND=1"
  docker rm -f rc2-\$ARM >/dev/null 2>&1
  docker run -d --name rc2-\$ARM --ipc=host --shm-size 16g --network host \$DEVS --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \\
    -e VLLM_ROCM_USE_AITER=1 \$RUST -v $B/cache-nightly:/root/.cache -v $MODELS_DIR:$MODELS_DIR:ro -v $O:/out \\
    --entrypoint bash $IMG -c 'vllm serve $MODELS_DIR/Qwen/Qwen4-35B-A3B-FP8 --served-model-name qwen4 --port $PORT \$(cat /out/args.txt)' >/dev/null
  for i in \$(seq 1 240); do curl -s localhost:$PORT/health >/dev/null && break; [ \$(docker ps -q -f name=rc2-\$ARM | wc -l) = 0 ] && break; sleep 5; done
  if curl -s localhost:$PORT/health >/dev/null; then
    python3 $B/scripts/recipe_checks.py $PORT \$A/checks.jsonl --lens 2048 > \$A/checks.log 2>&1
    for r in 1 2 3; do
      docker exec rc2-\$ARM vllm bench serve --backend openai --endpoint /v1/completions --model qwen4 --tokenizer $MODELS_DIR/Qwen/Qwen4-35B-A3B-FP8 --port $PORT --dataset-name random --random-input-len 1024 --random-output-len 1024 --random-range-ratio 0 --ignore-eos --num-prompts 32 --max-concurrency 1 --num-warmups 2 --seed 0 --trust-remote-code --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result --result-dir /out/\$ARM --result-filename bench-c1-r\$r.json > \$A/bench-c1-r\$r.log 2>&1
    done
  else echo START_FAILED > \$A/status.txt; fi
  docker logs rc2-\$ARM > \$A/serve.log 2>&1; docker rm -f rc2-\$ARM >/dev/null 2>&1
done
INNER
until gpu-lease run $G -- bash $O/inner.sh; do sleep 20; done
