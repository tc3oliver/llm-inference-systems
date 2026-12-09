#!/usr/bin/env bash
# eval_ab.sh OUT_DIR -- under `gpu-lease run -n 1`. Repo harness (evals.run), one server at a time, not timed:
# gsm8k n=400 seed 0 no-thinking max-tokens 1024 and the seeded tool-call set n=200. Same seeds in both arms (paired).
# Env: MODEL_A, MODEL_B, ENV_A, ENV_B, REPO (repo root), EVAL_PY (python with httpx).
set -euo pipefail
out=$1; here=$(cd "$(dirname "$0")" && pwd); g="$here/../grade"
: "${MODEL_A:?}" "${MODEL_B:?}" "${REPO:?}" "${EVAL_PY:?}"
mkdir -p "$out"
"$g/bus_check.sh" | sed 's/ 0000:.*//' | tee -a "$out/meta"
extra=(--gpu-memory-utilization 0.85 --max-num-seqs 32 --tool-call-parser qwen4 --reasoning-parser qwen4 --enable-auto-tool-choice)
trap 'docker rm -f ab-E >/dev/null 2>&1 || true' EXIT
for arm in A B; do
  if [[ $arm == A ]]; then model=$MODEL_A; env=$ENV_A; else model=$MODEL_B; env=$ENV_B; fi
  ARM_ENV="$env" "$g/serve_arm.sh" ab-E 8331 "$model" "${extra[@]}"
  echo "{\"arm\":\"$arm\",\"env\":\"$env\",\"start\":\"$(date -Is)\"}" >>"$out/meta"
  for spec in "gsm8k 400" "tools 200"; do
    set -- $spec
    ( cd "$REPO" && "$EVAL_PY" -m evals.run --base-url http://localhost:8331/v1 --model qwen4 --tasks "$1" --n "$2" --seed 0 \
        --no-thinking --max-tokens 1024 --out "$out/$1-$arm.jsonl" >"$out/$1-$arm.log" 2>&1 ) || echo "$1 $arm failed" >&2
  done
  echo "{\"arm\":\"$arm\",\"end\":\"$(date -Is)\"}" >>"$out/meta"
  docker logs ab-E >"$out/server-$arm.log" 2>&1 || true
  docker rm -f ab-E >/dev/null
done
