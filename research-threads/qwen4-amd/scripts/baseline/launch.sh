#!/bin/bash
# usage: launch.sh NAME PORT GPUIDS [vllm args...]   e.g. launch.sh q4-a 8100 3 --speculative-config '{...}'
B=$WORK
NAME=$1; PORT=$2; IDS=$3; shift 3
export IMAGE=vllm/vllm-openai-rocm:qwen4-gfx942
exec gpu-lease run $IDS -- $B/scripts/serve.sh $NAME $PORT --trust-remote-code --tool-call-parser qwen4 --reasoning-parser qwen4 --enable-auto-tool-choice "$@"
