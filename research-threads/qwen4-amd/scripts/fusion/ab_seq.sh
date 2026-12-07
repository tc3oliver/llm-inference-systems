#!/usr/bin/env bash
# ab_seq.sh OUT_DIR -- run inside `gpu-lease run -n 1`. One server at a time on the leased GPU (valid absolute TPOT).
# Rounds alternate A B A B A B; each round starts the arm's server, warms it, benches c in $CONCS, stops it.
# Env: MODEL_A, MODEL_B, ENV_A, ENV_B (docker -e flags), TOKENIZER_DIR, NAME, CONCS ("1 8 32"), EXTRA (serve args).
set -euo pipefail
out=$1
here=$(cd "$(dirname "$0")" && pwd); g="$here/../grade"
: "${MODEL_A:?}" "${MODEL_B:?}" "${TOKENIZER_DIR:?}"
name=${NAME:-abseq}; concs=${CONCS:-"1 8 32"}
# Container and port are per job: two jobs once shared a fixed port and container name, so each bench could hit the
# other job's server and each job removed the other's container. PORT overrides; the default is derived from NAME.
ctr=ab-S-$name; port=${PORT:-$((8500 + $(printf %s "$name" | cksum | cut -d' ' -f1) % 400))}
extra=(--max-num-seqs 64 ${EXTRA:-})
mkdir -p "$out"
"$g/bus_check.sh" | sed 's/ 0000:.*//' | tee -a "$out/$name.meta"
trap 'docker rm -f "$ctr" >/dev/null 2>&1 || true' EXIT
ncompl() { docker logs "$ctr" 2>&1 | grep -c 'POST /v1/completions' || true; }
check_cell() {  # check_cell TAG EXPECTED BEFORE: this server received exactly the cell's requests
  local got=$(( $(ncompl) - $3 ))
  if [[ $got -ne $2 ]]; then
    echo "CONTAMINATED $1: server $ctr got $got completion requests, expected $2" | tee -a "$out/$name.meta" >&2; exit 6
  fi
}
echo "{\"name\":\"$name\",\"env_A\":\"$ENV_A\",\"env_B\":\"$ENV_B\",\"extra\":\"${extra[*]}\",\"start\":\"$(date -Is)\"}" >>"$out/$name.meta"
i=0
for arm in A B A B A B; do
  if [[ $arm == A ]]; then model=$MODEL_A; env=$ENV_A; else model=$MODEL_B; env=$ENV_B; fi
  if curl -sf "http://localhost:$port/health" >/dev/null; then echo "PORT BUSY $port before $ctr starts" >&2; exit 7; fi
  ARM_ENV="$env" "$g/serve_arm.sh" "$ctr" $port "$model" "${extra[@]}"
  for c in $concs; do
    np=32; [[ $c == 8 ]] && np=64; [[ $c == 32 ]] && np=128
    n0=$(ncompl)
    "$g/bench_one.sh" $port "$out/warm" "$name-$arm-c$c-w$i" "$c" 16 99
    "$g/bench_one.sh" $port "$out" "$name-$arm-c$c-r$i" "$c" "$np" "$((i/2))"
    check_cell "$name-$arm-c$c-r$i" $((16 + 2 + np + 2)) "$n0"  # bench_one sends --num-warmups 2 before each run
  done
  docker logs "$ctr" >"$out/$name.server-$arm-r$i.log" 2>&1 || true
  docker rm -f "$ctr" >/dev/null 2>&1 || true
  i=$((i+1))
done
echo "{\"name\":\"$name\",\"end\":\"$(date -Is)\"}" >>"$out/$name.meta"
