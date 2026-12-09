#!/bin/bash
# under gpu-lease (one GPU; env WORK, MODELS_DIR; gpu-dev-args maps the lease to device nodes): rocprofv3 kernel trace of decode c=1/8, AITER off, default vs tuned MoE config, ABAB order. /work/scripts/profile_run.py is ../baseline/profile_run.py.
E=${WORK:?}/fmoe-tune; B=${WORK:?}/baseline
IMG=vllm/vllm-openai-rocm:qwen4-gfx942
CFGDIR=/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/configs
TJ='E=256,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json'
G=$GPU_LEASE_IDS; DEVS=$(gpu-dev-args $G)
source $E/scripts/isoguard.sh
for tag in default-1 tuned-1 default-2 tuned-2; do
  arm=${tag%-*}; O=$E/profile/$tag; mkdir -p $O
  extra=""; [ $arm = tuned ] && extra="-v $E/triton/tp1/$TJ:$CFGDIR/$TJ:ro"
  echo "[prof] $(date -Is) $tag gpu$G pre: $(iso_wait)" >> $E/profile/order.log
  iso_start fmoe-prof $O/gpucheck.log
  docker rm -f fmoe-prof >/dev/null 2>&1
  docker run --rm --name fmoe-prof --ipc=host --shm-size 16g --network none $DEVS --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
    -e VLLM_ROCM_USE_AITER=0 -e PROF_MTP=0 -e MODELS_DIR=/models $extra -v $B/cache:/root/.cache -v $MODELS_DIR:/models:ro -v $E:/work --entrypoint bash $IMG -c \
    "cd /work/profile/$tag && rocprofv3 --kernel-trace --selected-regions --output-format csv -d /work/profile/$tag/rocprof -o k -- python3 /work/scripts/profile_run.py /work/profile/$tag decode:1,decode:8" > $O/run.log 2>&1
  echo "[prof] $(date -Is) end $tag $(iso_stop $O/gpucheck.log)" >> $E/profile/order.log
done
echo "[prof] done $(date -Is)" >> $E/profile/order.log
