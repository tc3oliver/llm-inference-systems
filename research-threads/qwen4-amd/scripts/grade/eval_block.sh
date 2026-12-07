#!/usr/bin/env bash
# eval_block.sh OUT_DIR -- run inside `gpu-lease run -n 1`. Not timed.
# Status: produced tools.csv. Its GSM8K step hung both engines (two servers under concurrent batched load on
# one GPU) and gave no scores; GSM8K was run with gsm8k_serial.sh instead. Do not reuse the concurrent GSM8K step.
# Serves arm A and arm O on the leased GPU and runs, for both arms in parallel:
#   1) the repo's seeded tool-call set: evals.run --tasks tools --n 200 --seed 0 --no-thinking
#   2) lm_eval gsm8k, 5-shot, all 1319, greedy, local-completions.
# Env: MODEL_A, MODEL_O, REPO (repo root), EVAL_PY (python with httpx), UV_CACHE_DIR, AITER (0|1).
# lm_eval's per-sample logs hold prompt and completion text: they stay in OUT_DIR (outside the repo).
set -euo pipefail
out=$1; here=$(cd "$(dirname "$0")" && pwd)
: "${MODEL_A:?}" "${MODEL_O:?}" "${REPO:?}" "${EVAL_PY:?}"
mkdir -p "$out"
"$here/bus_check.sh" | tee -a "$out/meta"
export ARM_ENV=""; [[ "${AITER:-0}" == 1 ]] && export ARM_ENV="-e VLLM_ROCM_USE_AITER=1"
extra=(--gpu-memory-utilization 0.45 --max-num-seqs 32 --tool-call-parser qwen4 --reasoning-parser qwen4 --enable-auto-tool-choice)
cleanup() { for n in eval-A eval-O; do docker logs $n >"$out/server-$n.log" 2>&1 || true; docker rm -f $n >/dev/null 2>&1 || true; done; }
trap cleanup EXIT
"$here/serve_arm.sh" eval-A 8301 "$MODEL_A" "${extra[@]}"
"$here/serve_arm.sh" eval-O 8302 "$MODEL_O" "${extra[@]}"
echo "{\"arm_env\":\"$ARM_ENV\",\"extra\":\"${extra[*]}\",\"start\":\"$(date -Is)\"}" >>"$out/meta"
run_arm() {
  local arm=$1 port=$2
  ( cd "$REPO" && "$EVAL_PY" -m evals.run --base-url "http://localhost:$port/v1" --model qwen4 \
      --tasks tools --n 200 --seed 0 --no-thinking --max-tokens 1024 --out "$out/tools-$arm.jsonl" 2>"$out/tools-$arm.log" ) || echo "tools $arm failed" >&2
  uvx --offline --from 'lm-eval[api]==0.4.13' lm_eval --model local-completions \
      --model_args "model=qwen4,base_url=http://localhost:$port/v1/completions,num_concurrent=16,max_retries=3,tokenized_requests=False,tokenizer_backend=None" \
      --tasks gsm8k --num_fewshot 5 --batch_size 1 --seed 0 \
      --output_path "$out/gsm8k-$arm" --log_samples >"$out/gsm8k-$arm.log" 2>&1 || echo "gsm8k $arm failed" >&2
}
run_arm A 8301 & pa=$!
run_arm O 8302 & po=$!
wait $pa $po
echo "{\"end\":\"$(date -Is)\"}" >>"$out/meta"
