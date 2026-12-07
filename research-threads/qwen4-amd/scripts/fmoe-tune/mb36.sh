#!/bin/bash
# under gpu-lease (one GPU): mb_moe.py variants, default vs tuned config, interleaved; then rocprofv3 passes.
E=${WORK:?}/fmoe-tune; O=$E/mb36; mkdir -p $O
IMG=vllm/vllm-openai-rocm:qwen4-gfx942
CFGDIR=/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/configs
TJ='E=256,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json'
MS=${MS:-1,8,16,128}; REPS=${REPS:-2}; PROF=${PROF:-1}
source $E/scripts/isoguard.sh
V=("bm --layers 1 --calls 10 --ascale rand --same-routing" "bmdyn --layers 1 --calls 10 --ascale none --same-routing" "rot1 --layers 1 --calls 10 --ascale none" "cold --layers 40 --calls 40 --ascale none")
one() { # arm tag args... [prof]
  arm=$1; shift; extra=""; [ $arm = tuned ] && extra="-v $E/triton/tp1/$TJ:$CFGDIR/$TJ:ro"
  $E/scripts/drun.sh fmoe-mb36 $extra -e VLLM_ROCM_USE_AITER=0 --cap-add SYS_PTRACE --entrypoint bash $IMG -c "cd /tmp; $*" >> $O/run-$arm.log 2>&1
}
echo "[mb36] $(date -Is) start gpu$HIP_VISIBLE_DEVICES pre: $(iso_wait)" >> $O/order.log
iso_start fmoe-mb36 $O/gpucheck.log
for r in $(seq 1 $REPS); do for arm in default tuned; do for v in "${V[@]}"; do
  set -- $v; tag=$1; shift
  one $arm python3 /work/scripts/mb_moe.py /work/mb36/timing.jsonl $arm-$tag-r$r $MS "$@" --iters 50
done; done; done
if [ $PROF = 1 ]; then for arm in default tuned; do for v in "${V[@]}"; do
  set -- $v; tag=$1; shift
  one $arm rocprofv3 --kernel-trace --selected-regions --output-format csv -d /work/mb36/prof/$arm-$tag -o k -- python3 /work/scripts/mb_moe.py /work/mb36/prof.jsonl $arm-$tag $MS "$@" --iters 5 --prof
done; done; fi
echo "[mb36] $(date -Is) end $(iso_stop $O/gpucheck.log)" >> $O/order.log
