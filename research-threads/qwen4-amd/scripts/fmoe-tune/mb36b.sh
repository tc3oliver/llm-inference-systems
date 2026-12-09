#!/bin/bash
# under gpu-lease (one GPU): warm-picked (tuned) vs cold-picked (tunedrot) config file, mb_moe.py cold and bm variants.
E=${WORK:?}/fmoe-tune; O=$E/mb36b; mkdir -p $O
IMG=vllm/vllm-openai-rocm:qwen4-gfx942
CFGDIR=/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/configs
TJ='E=256,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json'
MS=${MS:-1,4,8}; REPS=${REPS:-3}
source $E/scripts/isoguard.sh
V=("bm --layers 1 --calls 10 --ascale rand --same-routing" "cold --layers 40 --calls 40 --ascale none")
one() { arm=$1; shift
  case $arm in tuned) f=$E/triton/tp1/$TJ ;; tunedrot) f=$E/tune-rot/$TJ ;; esac
  $E/scripts/drun.sh fmoe-mb36b -v "$f:$CFGDIR/$TJ:ro" -e VLLM_ROCM_USE_AITER=0 --entrypoint bash $IMG -c "cd /tmp; $*" >> $O/run-$arm.log 2>&1
}
echo "[mb36b] $(date -Is) start gpu$HIP_VISIBLE_DEVICES pre: $(iso_wait)" >> $O/order.log
iso_start fmoe-mb36b $O/gpucheck.log
for r in $(seq 1 $REPS); do for arm in tuned tunedrot; do for v in "${V[@]}"; do
  set -- $v; tag=$1; shift
  one $arm python3 /work/scripts/mb_moe.py /work/mb36b/timing.jsonl $arm-$tag-r$r $MS "$@" --iters 50
done; done; done
for arm in tuned tunedrot; do set -- ${V[1]}; tag=$1; shift
  one $arm rocprofv3 --kernel-trace --selected-regions --output-format csv -d /work/mb36b/prof/$arm-$tag -o k -- python3 /work/scripts/mb_moe.py /work/mb36b/prof.jsonl $arm-$tag $MS "$@" --iters 5 --prof
done
echo "[mb36b] $(date -Is) end $(iso_stop $O/gpucheck.log)" >> $O/order.log
