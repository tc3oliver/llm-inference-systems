#!/bin/bash
# usage: f38_run.sh GPU PORT TAG IMAGE AITER K   ; 6 attempts of c=4 bench against one server; records health after each attempt
B=${WORK:?}; G=$1; PORT=$2; TAG=$3; IMG=$4; A=$5; K=$6; O=$B/f38/$TAG; mkdir -p $O
{ echo "exec vllm serve $MODELS_DIR/Qwen/Qwen4-35B-A3B-FP8 --served-model-name qwen4 --port $PORT --trust-remote-code --max-model-len 16384 --tool-call-parser qwen4 --reasoning-parser qwen4 --enable-auto-tool-choice \\"
  if [ "$K" != 0 ]; then echo "--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":$K}'"; else echo ""; fi; } > $O/serve.sh
cat > $O/inner.sh <<INNER
DEVS=\$(gpu-dev-args \$HIP_VISIBLE_DEVICES); echo gpu=\$HIP_VISIBLE_DEVICES > $O/gpu.txt
docker rm -f f38-$TAG >/dev/null 2>&1
docker run -d --name f38-$TAG --ipc=host --shm-size 16g --network host \$DEVS --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \\
  -e VLLM_ROCM_USE_AITER=$A -v $B/cache:/root/.cache -v $MODELS_DIR:$MODELS_DIR:ro -v $O:/out --entrypoint bash $IMG /out/serve.sh >/dev/null
for i in \$(seq 1 240); do curl -s localhost:$PORT/health >/dev/null && break; [ \$(docker ps -q -f name=f38-$TAG | wc -l) = 0 ] && break; sleep 5; done
for a in 1 2 3 4 5 6; do
  if ! curl -s -m 5 localhost:$PORT/health >/dev/null; then echo "attempt \$a: server unreachable before bench" >> $O/attempts.txt; break; fi
  timeout 600 docker run --rm --network host --entrypoint vllm -v $MODELS_DIR:$MODELS_DIR:ro -v $B/cache:/root/.cache $IMG bench serve --backend vllm --base-url http://localhost:$PORT --model qwen4 --tokenizer $MODELS_DIR/Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code --dataset-name random --random-input-len 1024 --random-output-len 256 --seed \$a --ignore-eos --num-prompts 16 --max-concurrency 4 --num-warmups 2 > $O/bench-\$a.log 2>&1
  rc=\$?; ok=\$(grep -E 'Successful requests:' $O/bench-\$a.log | tr -s ' ' | cut -d' ' -f3); h=\$(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:$PORT/health)
  echo "attempt \$a: bench_rc=\$rc successful=\${ok:-none} health=\$h container_running=\$(docker ps -q -f name=f38-$TAG | wc -l)" >> $O/attempts.txt
done
docker logs f38-$TAG > $O/serve.log 2>&1; docker rm -f f38-$TAG >/dev/null 2>&1
INNER
until gpu-lease run $G -- bash $O/inner.sh; do sleep 20; done
