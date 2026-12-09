#!/bin/bash
# usage: bench.sh PORT TAG ISL OSL CONC NPROMPTS  -> results/bench-TAG-ISL-OSL-cCONC.json (client container, no GPU)
B=$WORK
PORT=$1; TAG=$2; ISL=$3; OSL=$4; C=$5; NP=$6; SEED=${7:-0}
docker run --rm --network host --entrypoint vllm -v $MODELS_DIR:$MODELS_DIR:ro -v $B/results:/r -v $B/cache:/root/.cache vllm/vllm-openai-rocm:qwen4 \
  bench serve --backend vllm --base-url http://localhost:$PORT --model qwen4 --tokenizer $MODELS_DIR/Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code \
  --dataset-name random --random-input-len $ISL --random-output-len $OSL --seed $SEED --ignore-eos \
  --num-prompts $NP --max-concurrency $C --num-warmups 2 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
  --save-result --result-dir /r --result-filename bench-$TAG-$ISL-$OSL-c$C-s$SEED.json
