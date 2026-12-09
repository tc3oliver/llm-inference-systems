#!/usr/bin/env bash
# ab_block.sh OUT_DIR  -- run inside `gpu-lease run -n 1`.
# Two servers on the same leased GPU (arm A and arm B, each with its own docker -e flags), benches alternate
# A B B A A B at c=1 and c=8 so both arms see the same GPU in time. Reuses ../grade/{serve_arm,bench_one,bus_check}.sh.
# Env: MODEL_A, MODEL_B (checkpoint dirs), ENV_A, ENV_B (docker -e flags), TOKENIZER_DIR, NAME (tag), CONCS ("1 8").
set -euo pipefail
out=$1
here=$(cd "$(dirname "$0")" && pwd); g="$here/../grade"
: "${MODEL_A:?}" "${MODEL_B:?}" "${TOKENIZER_DIR:?}"
name=${NAME:-ab}; concs=${CONCS:-"1 8"}
mkdir -p "$out"
"$g/bus_check.sh" | tee -a "$out/$name.meta"
extra=(--gpu-memory-utilization 0.45 --max-num-seqs 32)
pa=8301; pb=8302
cleanup() { docker logs ab-A >"$out/$name.server-A.log" 2>&1 || true; docker logs ab-B >"$out/$name.server-B.log" 2>&1 || true; docker rm -f ab-A ab-B >/dev/null 2>&1 || true; }
trap cleanup EXIT
ARM_ENV="$ENV_A" "$g/serve_arm.sh" ab-A $pa "$MODEL_A" "${extra[@]}"
ARM_ENV="$ENV_B" "$g/serve_arm.sh" ab-B $pb "$MODEL_B" "${extra[@]}"
echo "{\"name\":\"$name\",\"env_A\":\"$ENV_A\",\"env_B\":\"$ENV_B\",\"extra\":\"${extra[*]}\",\"start\":\"$(date -Is)\"}" >>"$out/$name.meta"
order=(A B B A A B)
for c in $concs; do
  np=32; [[ $c == 8 ]] && np=64
  "$g/bench_one.sh" $pa "$out/warm" "$name-A-c$c" "$c" 16 99
  "$g/bench_one.sh" $pb "$out/warm" "$name-B-c$c" "$c" 16 99
  for i in "${!order[@]}"; do
    arm=${order[$i]}; rep=$((i / 2)); port=$pa; [[ $arm == B ]] && port=$pb
    "$g/bench_one.sh" $port "$out" "$name-$arm-c$c-r$i" "$c" "$np" "$rep"
  done
done
echo "{\"name\":\"$name\",\"end\":\"$(date -Is)\"}" >>"$out/$name.meta"
