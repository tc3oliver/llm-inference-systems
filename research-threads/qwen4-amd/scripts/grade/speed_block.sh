#!/usr/bin/env bash
# speed_block.sh OUT_DIR SETTING  -- run inside `gpu-lease run -n 1`.
# Starts arm A and arm O on the same leased GPU, then alternates benches A B B A A B at c=1 and c=8.
# SETTING: aiter0 | aiter1 | mtp1-aiter0 | mtp1-aiter1. Env: MODEL_A, MODEL_O.
set -euo pipefail
out=$1; setting=$2
here=$(cd "$(dirname "$0")" && pwd)
: "${MODEL_A:?}" "${MODEL_O:?}"
export TOKENIZER_DIR=$MODEL_O
mkdir -p "$out"
"$here/bus_check.sh" | tee -a "$out/$setting.meta"
extra=(--gpu-memory-utilization 0.45 --max-num-seqs 32)
case $setting in
  aiter0) export ARM_ENV="" ;;
  aiter1) export ARM_ENV="-e VLLM_ROCM_USE_AITER=1" ;;
  mtp1-aiter0) export ARM_ENV=""; extra+=(--speculative-config '{"method":"mtp","num_speculative_tokens":1}') ;;
  mtp1-aiter1) export ARM_ENV="-e VLLM_ROCM_USE_AITER=1"; extra+=(--speculative-config '{"method":"mtp","num_speculative_tokens":1}') ;;
  *) echo "unknown setting $setting" >&2; exit 2 ;;
esac
concs=(1 8); [[ $setting == mtp1-* ]] && concs=(1)
pa=8201; po=8202
cleanup() { docker logs grade-A >"$out/$setting.server-A.log" 2>&1 || true; docker logs grade-O >"$out/$setting.server-O.log" 2>&1 || true; docker rm -f grade-A grade-O >/dev/null 2>&1 || true; }
trap cleanup EXIT
"$here/serve_arm.sh" grade-A $pa "$MODEL_A" "${extra[@]}"
"$here/serve_arm.sh" grade-O $po "$MODEL_O" "${extra[@]}"
echo "{\"setting\":\"$setting\",\"arm_env\":\"$ARM_ENV\",\"extra\":\"${extra[*]}\",\"start\":\"$(date -Is)\"}" >>"$out/$setting.meta"
order=(A O O A A O)
for c in "${concs[@]}"; do
  np=32; [[ $c == 8 ]] && np=64
  # warm both servers at this concurrency before timing
  "$here/bench_one.sh" $pa "$out/warm" "$setting-A-c$c" "$c" 16 99
  "$here/bench_one.sh" $po "$out/warm" "$setting-O-c$c" "$c" 16 99
  for i in "${!order[@]}"; do
    arm=${order[$i]}; rep=$((i / 2)); port=$pa; [[ $arm == O ]] && port=$po
    "$here/bench_one.sh" $port "$out" "$setting-$arm-c$c-r$i" "$c" "$np" "$rep"
  done
done
echo "{\"setting\":\"$setting\",\"end\":\"$(date -Is)\"}" >>"$out/$setting.meta"
