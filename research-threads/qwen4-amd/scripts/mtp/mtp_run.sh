#!/bin/bash
# usage: mtp_run.sh GPU PORT cfg...   cfg = TAG:AITER:K[:EXTRAENVS]  (K=0 off; EXTRAENVS = comma list NAME=VAL). One fresh server per cfg, sequential on one leased GPU.
B=${WORK:?}; cd $B
G=$1; PORT=$2; shift 2
for cfg in "$@"; do
  IFS=: read TAG A K XE <<< "$cfg"; NAME=q4-mtp-$TAG-g$G
  ARGS=(); [ "$K" != 0 ] && ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$K}")
  EE="-e VLLM_ROCM_USE_AITER=$A"; for kv in ${XE//,/ }; do EE="$EE -e $kv"; done; export EXTRA_ENV="$EE"
  nohup ./scripts/launch.sh $NAME $PORT $G "${ARGS[@]}" > logs/mtpserve-$TAG.log 2>&1 &
  until curl -s localhost:$PORT/health >/dev/null; do sleep 5; grep -q "Engine core initialization failed" logs/mtpserve-$TAG.log && break; docker ps -q -f name=$NAME | grep -q . || { [ $SECONDS -gt 60 ] && break; }; done
  if curl -s localhost:$PORT/health >/dev/null; then
    ./scripts/mtp_client.py $PORT mtp/$TAG.jsonl $TAG ${PASSES:+--passes $PASSES} > logs/mtpclient-$TAG.log 2>&1
    echo "$TAG gpu=$G aiter=$A k=$K env=$XE done $(date +%T)" >> logs/mtp_run.log
  else echo "$TAG START FAILED" >> logs/mtp_run.log; fi
  docker rm -f $NAME >/dev/null 2>&1; sleep 20
done
