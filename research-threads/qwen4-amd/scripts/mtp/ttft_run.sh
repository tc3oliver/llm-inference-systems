#!/bin/bash
# usage: ttft_run.sh GPU PORT TAG K [extra vllm serve args...]   (AITER off). One fresh server, bench cells with per-request TTFT + /metrics snapshots. Output: ttft/TAG/
B=${WORK:?}; cd $B
G=$1; PORT=$2; TAG=$3; K=$4; shift 4; O=$B/ttft/$TAG; mkdir -p $O
ARGS=(); [ "$K" != 0 ] && ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$K}")
NAME=q4-ttft-$TAG-g$G; export EXTRA_ENV="-e VLLM_ROCM_USE_AITER=0"
nohup ./scripts/launch.sh $NAME $PORT $G "${ARGS[@]}" "$@" > $O/serve.log 2>&1 &
SECONDS=0
until curl -s localhost:$PORT/health >/dev/null; do sleep 5; grep -q "Engine core initialization failed" $O/serve.log && break; [ $SECONDS -gt 1500 ] && break; done
snap() { curl -s localhost:$PORT/metrics | grep -v "^#" | grep -v "_bucket" > $O/metrics-$1.txt; }
if curl -s localhost:$PORT/health >/dev/null; then
  for cell in ${CELLS:-8,48,0 8,48,1 8,48,2 32,128,0 8,48,0 1,16,0}; do
    set -- ${cell//,/ }; C=$1; N=$2; S=$3; L=c$C-n$N-s$S-$(ls $O | grep -c "^bench-c$C-n$N-s$S")
    snap $L-before
    docker run --rm --network host --entrypoint vllm -v $MODELS_DIR:$MODELS_DIR:ro -v $O:/r -v $B/cache:/root/.cache vllm/vllm-openai-rocm:qwen4 \
      bench serve --backend vllm --base-url http://localhost:$PORT --model qwen4 --tokenizer $MODELS_DIR/Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code \
      --dataset-name random --random-input-len 1024 --random-output-len 256 --seed $S --ignore-eos --num-prompts $N --max-concurrency $C --num-warmups 2 \
      $BENCH_EXTRA --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result --save-detailed --result-dir /r --result-filename bench-$L.json > $O/bench-$L.log 2>&1
    snap $L-after
  done
  docker logs $NAME > $O/serve-full.log 2>&1
else echo START_FAILED > $O/status.txt; fi
docker rm -f $NAME >/dev/null 2>&1
