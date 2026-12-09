#!/usr/bin/env bash
# ab_gate.sh OUT_DIR MODEL_DIR FILES_DIR PROBE_FILE SETTING -- under `gpu-lease run -n 1`. Task #55, ab_seq.sh conventions.
# One server at a time; rounds stock patched stock patched stock patched (ABAB x3); per round warm, then c in $CONCS.
# Recipe MI300X command (vllm#72457) on the nightly image: VLLM_ROCM_USE_AITER=1, VLLM_USE_RUST_FRONTEND=1,
# --enable-prefix-caching --max-model-len auto, tool/reasoning parsers; SETTING mtp0 (no speculation) or mtp3 (the
# recipe's MTP3 config). `patched` mounts FILES_DIR/qwen3_moe.patched.py and shared_expert_gate.py (vllm#43190 rebased
# on the image; vllm43190-on-nightly-899943466.diff). Both arms mount the path probe (SGPROBE=1).
# Port 18975, container sg55-<setting> (unique to this job). Each cell must see exactly its completion requests.
# SETTING mtp0-nostream: mtp0 with VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 in both arms (control: shared expert serial).
set -euo pipefail
out=$1; model=$2; files=$3; probe=$4; setting=$5
here=$(cd "$(dirname "$0")" && pwd); g="$here/../grade"
export IMAGE=vllm/vllm-openai-rocm:nightly-899943466f2da961fc8b31da38a951547966b749 TOKENIZER_DIR=$model
: "${GPU_DOCKER_ARGS:?run under gpu-lease}"
concs=${CONCS:-"1 8"}; port=18975; ctr=sg55-$setting; name=sg-$setting
envx=""; [[ $setting == *-nostream ]] && envx="-e VLLM_DISABLE_SHARED_EXPERTS_STREAM=1"
spec=(); [[ $setting == mtp3 ]] && spec=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}')
mkdir -p "$out"
"$g/bus_check.sh" | sed 's/ 0000:.*//' | tee -a "$out/$name.meta"
trap 'docker rm -f "$ctr" >/dev/null 2>&1 || true' EXIT
ncompl() { docker logs "$ctr" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -c 'method=POST uri="/v1/completions"' || true; }
check_cell() {
  local got=$(( $(ncompl) - $3 ))
  if [[ $got -ne $2 ]]; then echo "CONTAMINATED $1: $ctr got $got, expected $2" | tee -a "$out/$name.meta" >&2; exit 6; fi
}
echo "{\"name\":\"$name\",\"setting\":\"$setting\",\"image\":\"$IMAGE\",\"start\":\"$(date -Is)\"}" >> "$out/$name.meta"
i=0
for arm in stock patched stock patched stock patched; do
  mounts="-v $(readlink -f "$probe"):/sgprobe/sitecustomize.py:ro"
  if [[ $arm == patched ]]; then
    P=/usr/local/lib/python3.14/dist-packages/vllm/model_executor
    mounts="$mounts -v $files/qwen3_moe.patched.py:$P/models/qwen3_moe.py:ro -v $files/shared_expert_gate.py:$P/layers/fused_moe/shared_expert_gate.py:ro"
  fi
  if curl -sf "http://localhost:$port/health" >/dev/null; then echo "PORT BUSY $port" >&2; exit 7; fi
  docker rm -f "$ctr" >/dev/null 2>&1 || true
  mkdir -p "$out/cache-$arm-$setting"
  docker run -d --name "$ctr" $GPU_DOCKER_ARGS --group-add video --ipc host --shm-size 16g --network host --memory 160g \
    -e HF_HUB_OFFLINE=1 -e VLLM_ROCM_USE_AITER=1 -e VLLM_USE_RUST_FRONTEND=1 -e SGPROBE=1 -e PYTHONPATH=/sgprobe $envx $mounts \
    -v "$out/cache-$arm-$setting":/root/.cache -v "$model":/model:ro "$IMAGE" /model --served-model-name qwen4 --port $port \
    --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len auto --enable-auto-tool-choice \
    --tool-call-parser qwen4 --reasoning-parser qwen4 "${spec[@]}" > /dev/null
  for _ in $(seq 1 180); do
    curl -sf "http://localhost:$port/health" >/dev/null && break
    docker ps --format '{{.Names}}' | grep -qx "$ctr" || { echo "DIED $ctr" >&2; docker logs "$ctr" > "$out/$name.died-$arm-r$i.log" 2>&1; exit 4; }
    sleep 5
  done
  curl -sf "http://localhost:$port/health" >/dev/null || { echo "TIMEOUT $ctr" >&2; exit 5; }
  for c in $concs; do
    np=32; [[ $c == 8 ]] && np=64
    n0=$(ncompl)
    "$g/bench_one.sh" $port "$out/warm" "$name-$arm-c$c-w$i" "$c" 16 99
    "$g/bench_one.sh" $port "$out" "$name-$arm-c$c-r$i" "$c" "$np" "$((i/2))"
    check_cell "$name-$arm-c$c-r$i" $((16 + 2 + np + 2)) "$n0"
  done
  docker logs "$ctr" > "$out/$name.server-$arm-r$i.log" 2>&1 || true
  docker rm -f "$ctr" >/dev/null 2>&1 || true
  echo "$(date -Is) $name $arm r$i done" >> "$out/$name.meta"
  i=$((i+1))
done
echo "{\"name\":\"$name\",\"end\":\"$(date -Is)\"}" >> "$out/$name.meta"
