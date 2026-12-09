#!/usr/bin/env bash
# bench_one.sh PORT OUT_DIR TAG CONC NPROMPTS SEED [ISL OSL] -> OUT_DIR/TAG.json  (client container, no GPU)
set -euo pipefail
port=$1; out=$2; tag=$3; c=$4; np=$5; seed=$6; isl=${7:-1024}; osl=${8:-256}
tok=${TOKENIZER_DIR:?official checkpoint dir for the tokenizer}
image=${IMAGE:-vllm/vllm-openai-rocm:qwen4-gfx942}
mkdir -p "$out"
docker run --rm --network host --entrypoint vllm -v "$tok":/tok:ro -v "$(cd "$out" && pwd)":/r "$image" \
  bench serve --backend vllm --base-url "http://localhost:$port" --model qwen4 --tokenizer /tok --trust-remote-code \
  --dataset-name random --random-input-len "$isl" --random-output-len "$osl" --seed "$seed" --ignore-eos \
  --num-prompts "$np" --max-concurrency "$c" --num-warmups 2 --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,90,99 --save-result --result-dir /r --result-filename "$tag.json" >"$out/$tag.log" 2>&1
echo "BENCH $tag done"
