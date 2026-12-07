#!/bin/bash
# usage: serve.sh NAME PORT [extra vllm serve args...]   (run under gpu-lease; HIP_VISIBLE_DEVICES holds the HOST gpu ids)
# Passes only the leased GPUs' render+card nodes; container HIP index 0..n-1 then maps to them. No *_VISIBLE_DEVICES inside.
NAME=$1; PORT=$2; shift 2
B=$WORK
# gpu-dev-args prints the --device flags (render and card node) of the leased host GPU(s); site-specific helper
DEVS=$(gpu-dev-args ${HIP_VISIBLE_DEVICES})
BUSES=""
echo "host_gpus=$HIP_VISIBLE_DEVICES bdf=$BUSES devs=$DEVS" | tee $B/logs/$NAME.gpu.txt
docker rm -f $NAME >/dev/null 2>&1
( sleep 60; for i in $(seq 1 30); do docker exec $NAME python3 -c "import torch;print('container_sees',torch.cuda.device_count(),[torch.cuda.get_device_properties(i).pci_bus_id if hasattr(torch.cuda.get_device_properties(i),'pci_bus_id') else None for i in range(torch.cuda.device_count())])" >> $B/logs/$NAME.gpu.txt 2>&1 && break; sleep 10; done ) &
exec docker run --rm --name $NAME --ipc=host --shm-size 16g --network host \
  --device /dev/kfd $DEVS --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  ${EXTRA_ENV} ${EXTRA_MOUNT} -v $B/cache:/root/.cache -v $MODELS_DIR:$MODELS_DIR:ro -v $B:/out \
  ${IMAGE:-vllm/vllm-openai-rocm:qwen4} $MODELS_DIR/Qwen/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4 --port $PORT --max-model-len 16384 "$@"
