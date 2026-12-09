#!/bin/bash
# usage: tpot_run.sh GPU PORT cfg...  cfg = TAG:AITER:K[:ENVS]. One fresh server per cfg, c=1 random 1024/256, 32 prompts, seeds 0,1,2 (3 reps). Results: results/bench-TAG-1024-256-c1-sN.json
B=${WORK:?}; cd $B
G=$1; PORT=$2; shift 2
for cfg in "$@"; do
  IFS=: read TAG A K XE <<< "$cfg"; NAME=q4-tpot-$TAG-g$G
  ARGS=(); [ "$K" != 0 ] && ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$K}")
  EE="-e VLLM_ROCM_USE_AITER=$A"; for kv in ${XE//,/ }; do EE="$EE -e $kv"; done; export EXTRA_ENV="$EE"
  nohup ./scripts/launch.sh $NAME $PORT $G "${ARGS[@]}" > logs/tpotserve-$TAG.log 2>&1 &
  SECONDS=0; until curl -s localhost:$PORT/health >/dev/null; do sleep 5; [ $SECONDS -gt 1200 ] && break; done
  if curl -s localhost:$PORT/health >/dev/null; then
    for s in 0 1 2; do ./scripts/bench.sh $PORT $TAG 1024 256 1 32 $s > logs/tpotbench-$TAG-s$s.log 2>&1; done
    echo "$TAG gpu=$G aiter=$A k=$K env=$XE done $(date +%T)" >> logs/tpot_run.log
  else echo "$TAG START FAILED" >> logs/tpot_run.log; fi
  docker rm -f $NAME >/dev/null 2>&1; sleep 20
done
