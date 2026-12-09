#!/bin/bash
# prof_arm.sh TAG K -- kernel trace of one arm (K = MTP tokens, 0 = off). Run inside a one-GPU lease so both arms share the GPU.
# Env: LAB (work dir holding cache/ and scripts/ and receiving profile/), MODEL (checkpoint dir), CORPUS (dir of *.md used as
# prompt text), GPU_DEV_ARGS (docker device flags of the leased GPU), IMAGE (vllm/vllm-openai-rocm nightly image).
set -u
: "${LAB:?}" "${MODEL:?}" "${CORPUS:?}" "${GPU_DEV_ARGS:?}" "${IMAGE:?}"
TAG=$1; K=$2
O=$LAB/profile/$TAG; mkdir -p $O; chmod 777 $O
docker rm -f rprof-$TAG >/dev/null 2>&1
docker run --rm --name rprof-$TAG --ipc=host --shm-size 16g --network host $GPU_DEV_ARGS --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -e VLLM_ROCM_USE_AITER=1 -e MODEL_PATH=/model -e PROF_MTP=$K -v $LAB/cache:/root/.cache -v $MODEL:/model:ro -v $LAB:/out -v $CORPUS:/corpus:ro \
  --entrypoint bash $IMAGE -c \
  "cd /out/profile/$TAG && rocprofv3 --kernel-trace --selected-regions --output-format csv -d /out/profile/$TAG/rocprof -o k -- python3 /out/scripts/profile_recipe.py /out/profile/$TAG decode:1,decode:8 /corpus" > $O/run.log 2>&1
echo "exit=$?" >> $O/run.log
