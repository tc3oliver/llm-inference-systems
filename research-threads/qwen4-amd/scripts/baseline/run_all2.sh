#!/bin/bash
# usage: run_all2.sh GPU PORT cfg...   cfg = AITER:K[:TAGSUFFIX[:cells]]  (K = 0 off, else num_speculative_tokens). Sequential on one leased GPU.
B=$WORK; cd $B
G=$1; PORT=$2; shift 2
for cfg in "$@"; do
  IFS=: read A K SFX CELLS <<< "$cfg"; TAG=a$A-mtp$K$SFX; NAME=q4-$TAG-g$G
  ARGS=(); [ "$K" != 0 ] && ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$K}")
  if ! curl -s localhost:$PORT/health >/dev/null; then
    [ "$A" = 1 ] && export EXTRA_ENV="-e VLLM_ROCM_USE_AITER=1" || export EXTRA_ENV=""
    nohup ./scripts/launch.sh $NAME $PORT $G "${ARGS[@]}" > logs/serve-$TAG.log 2>&1 &
  else NAME=q4-a; cp logs/serve-a0-mtp0.log logs/serve-$TAG.log 2>/dev/null; fi
  until curl -s localhost:$PORT/health >/dev/null; do sleep 5; grep -q "Engine core initialization failed" logs/serve-$TAG.log && break; done
  if grep -q "Engine core initialization failed" logs/serve-$TAG.log; then echo "$TAG START FAILED" >> logs/run_all.log; docker rm -f $NAME >/dev/null 2>&1; sleep 15; continue; fi
  ./scripts/matrix.py $PORT $TAG results/matrix-$TAG.jsonl ${CELLS:+--cells ${CELLS//-/:}} --meta tp=1 mtp_k=$K aiter=$A image=ef02453dcb40 host_gpu=$G gpu_isolation_checked=1 > logs/matrix-$TAG.log 2>&1
  docker rm -f $NAME >/dev/null 2>&1; sleep 20
  echo "$TAG done $(date +%T)" >> logs/run_all.log
done
