#!/usr/bin/env bash
# topk-reduction.md. One subcommand per GPU job (run each through the GPU wrapper):
#   arms    build the config-copy arms under ARMS_DIR (CPU only, no GPU)
#   kl      quant_kl score of every static arm
#   dynk    quant_kl score of oQ4h-hc8 k8 with the dynamic-k hook, four thresholds
#   speed   rounds of harness cells, one server start per arm, arm order rotated each round
# Env: OMLX_SRC (research oMLX checkout; its venv python is used), the harness OMLX_* env for `speed`,
#   H E C        checkpoint dirs of oQ4h-hc8, oQ4e, oQ3.5h-hc8
#   ARMS_DIR     parent directory holding all arms
#   KL_CACHE     quant_kl reference cache
#   OUT          output directory for jsonl files
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
PY="$OMLX_SRC/.venv/bin/python"; export PYTHONPATH="$repo" OMLX_SRC
HN=Qwen4-35B-A3B-oQ4h-hc8-mtp; EN=Qwen4-35B-A3B-oQ4e-mtp; CN=Qwen4-35B-A3B-oQ3.5h-hc8-mtp
arms=("$HN-k8" "$HN-k7" "$HN-k6" "$HN-k5" "$EN-k8" "$EN-k7" "$EN-k6" "$EN-k5" "$CN-k8")

case "$1" in
arms)
  mkdir -p "$ARMS_DIR"
  for pair in "$HN:$H" "$EN:$E" "$CN:$C"; do
    n="${pair%%:*}"; d="${pair#*:}"
    for k in 8 7 6 5; do
      [[ $n == "$CN" && $k != 8 ]] && continue
      [[ -e "$ARMS_DIR/$n-k$k" ]] || "$PY" -m tools.optkit.topk_arm "$d" "$ARMS_DIR/$n-k$k" "$k"
    done
  done
  ls "$ARMS_DIR" ;;
kl)
  mkdir -p "$OUT"
  for a in "${arms[@]}"; do
    "$PY" -m tools.quant_kl score --cache "$KL_CACHE" --model "$ARMS_DIR/$a" --out "$OUT/kl-$a.jsonl"
  done ;;
dynk)
  mkdir -p "$OUT"
  for tau in 0.04 0.06 0.08 0.10; do
    TOPK_TAU=$tau TOPK_STATS_OUT="$OUT/dynk-$tau-stats.json" PYTHONPATH="$here/dynamic-k:$repo" \
      "$PY" -m tools.quant_kl score --cache "$KL_CACHE" --model "$ARMS_DIR/$HN-k8" --out "$OUT/kl-$HN-dynk-$tau.jsonl"
  done ;;
speed)
  mkdir -p "$OUT"; tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"; "$PY" -m harness.server stop >/dev/null 2>&1 || true' EXIT
  export OMLX_MODEL_DIR="$ARMS_DIR"
  # The oQ4e nofuse arm is the k8 weights served with the routed-decode patch off (qwen4-mac hook).
  names=("${arms[@]}" "$EN-k8-nofuse")
  for r in 0 1 2; do
    "$PY" - "$r" "$tmp/round.yaml" <<'PY'
import sys, yaml
r = int(sys.argv[1])
instr = "Continue the module above. Write three more functions in the same style, each with a one-line docstring. Output code only."
cells = []
for mtp in ("off", "mtp1"):
    s = {"mtp_enabled": mtp == "mtp1", "mtp_adaptive_max_depth": None,
         "mtp_fixed_depth": 1 if mtp == "mtp1" else None,
         "trust_remote_code": True, "specprefill_enabled": False, "qwen4_ple_ssd_offload": False}
    for tok, seed in ((1024, 430), (8192, 431)):
        cells.append({"name": f"{mtp}/code/{tok // 1024}k", "settings": s,
                      "workload": {"prompt_tokens": tok, "kind": "code", "seed": seed, "instruction": instr},
                      "repeats": 1, "repeat_offset": r})
yaml.safe_dump({"exp": "qwen4-compression-topk", "reload_on_change": True,
                "defaults": {"endpoint": "openai", "max_tokens": 256, "temperature": 0,
                             "chat_template_kwargs": {"enable_thinking": False}, "seed": 7,
                             "warmup": 1, "record_output": False, "sample_memory": True},
                "cells": cells}, open(sys.argv[2], "w"), sort_keys=False)
PY
    n=${#names[@]}
    for ((i = 0; i < n; i++)); do
      a="${names[(i + r) % n]}"; model="$a"; hook=""
      [[ $a == *-nofuse ]] && { model="${a%-nofuse}"; hook="$repo/research-threads/qwen4-mac/scripts/no-routed-decode"; }
      "$PY" -m harness.server stop >/dev/null 2>&1 || true
      MODEL="$model" PYTHONPATH="${hook:+$hook:}$repo" "$PY" -m harness.server start
      MODEL="$model" MODEL_REVISION="$a" "$PY" -m harness.run --config "$tmp/round.yaml" --out "$OUT/speed-$a.jsonl"
    done
  done ;;
esac
