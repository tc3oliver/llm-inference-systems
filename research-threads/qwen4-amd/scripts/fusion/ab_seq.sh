#!/usr/bin/env bash
# ab_seq.sh OUT_DIR -- run inside `gpu-lease run -n 1`. One server at a time on the leased GPU (valid absolute TPOT).
# Rounds alternate A B A B A B; each round starts the arm's server, warms it, benches c in $CONCS, stops it.
# Env: MODEL_A, MODEL_B, ENV_A, ENV_B (docker -e flags), TOKENIZER_DIR, NAME, CONCS ("1 8 32"), EXTRA (serve args).
set -euo pipefail
out=$1
here=$(cd "$(dirname "$0")" && pwd); g="$here/../grade"
: "${MODEL_A:?}" "${MODEL_B:?}" "${TOKENIZER_DIR:?}"
name=${NAME:-abseq}; concs=${CONCS:-"1 8 32"}; port=8311
extra=(--max-num-seqs 64 ${EXTRA:-})
mkdir -p "$out"
"$g/bus_check.sh" | sed 's/ 0000:.*//' | tee -a "$out/$name.meta"
trap 'docker rm -f ab-S >/dev/null 2>&1 || true' EXIT
echo "{\"name\":\"$name\",\"env_A\":\"$ENV_A\",\"env_B\":\"$ENV_B\",\"extra\":\"${extra[*]}\",\"start\":\"$(date -Is)\"}" >>"$out/$name.meta"
i=0
for arm in A B A B A B; do
  if [[ $arm == A ]]; then model=$MODEL_A; env=$ENV_A; else model=$MODEL_B; env=$ENV_B; fi
  ARM_ENV="$env" "$g/serve_arm.sh" ab-S $port "$model" "${extra[@]}"
  for c in $concs; do
    np=32; [[ $c == 8 ]] && np=64; [[ $c == 32 ]] && np=128
    "$g/bench_one.sh" $port "$out/warm" "$name-$arm-c$c-w$i" "$c" 16 99
    "$g/bench_one.sh" $port "$out" "$name-$arm-c$c-r$i" "$c" "$np" "$((i/2))"
  done
  docker logs ab-S >"$out/$name.server-$arm-r$i.log" 2>&1 || true
  docker rm -f ab-S >/dev/null 2>&1 || true
  i=$((i+1))
done
echo "{\"name\":\"$name\",\"end\":\"$(date -Is)\"}" >>"$out/$name.meta"
