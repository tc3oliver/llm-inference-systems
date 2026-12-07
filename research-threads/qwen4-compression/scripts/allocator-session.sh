#!/usr/bin/env bash
# allocator-v2.md, step 1 after the kill: one matched decode session of oQ4e, oQ4h-hc8 and oQ3.5h-hc8, so the oQe/oQh term can be
# tested leave-one-session-out. One GPU job (run it through the GPU wrapper). Three rounds, arm order rotated each round, one server
# start per arm per round, MTP off, code prompts of 1K and 8K tokens, warm cache, c1, 256 output tokens, thinking off.
# Env: OMLX_SRC, the harness OMLX_* variables (port 8011), MODEL_DIRS (space-separated checkpoint directories), OUT (output directory).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
PY="$OMLX_SRC/.venv/bin/python"; export PYTHONPATH="$repo"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"; "$PY" -m harness.server stop >/dev/null 2>&1 || true' EXIT
mkdir -p "$OUT" "$tmp/models"
for d in $MODEL_DIRS; do ln -s "$d" "$tmp/models/$(basename "$d")"; done
export OMLX_MODEL_DIR="$tmp/models"
names=(Qwen4-35B-A3B-oQ4e-mtp Qwen4-35B-A3B-oQ4h-hc8-mtp Qwen4-35B-A3B-oQ3.5h-hc8-mtp)
for r in 0 1 2; do
  "$PY" - "$r" "$tmp/round.yaml" <<'PY'
import sys, yaml
r = int(sys.argv[1])
instr = "Continue the module above. Write three more functions in the same style, each with a one-line docstring. Output code only."
s = {"mtp_enabled": False, "mtp_adaptive_max_depth": None, "mtp_fixed_depth": None,
     "trust_remote_code": True, "specprefill_enabled": False, "qwen4_ple_ssd_offload": False}
cells = [{"name": f"off/code/{tok // 1024}k", "settings": s,
          "workload": {"prompt_tokens": tok, "kind": "code", "seed": seed, "instruction": instr},
          "repeats": 1, "repeat_offset": r} for tok, seed in ((1024, 430), (8192, 431))]
yaml.safe_dump({"exp": "qwen4-compression-allocator-v2", "reload_on_change": True,
                "defaults": {"endpoint": "openai", "max_tokens": 256, "temperature": 0,
                             "chat_template_kwargs": {"enable_thinking": False}, "seed": 7,
                             "warmup": 1, "record_output": False, "sample_memory": True},
                "cells": cells}, open(sys.argv[2], "w"), sort_keys=False)
PY
  n=${#names[@]}
  for ((i = 0; i < n; i++)); do
    a="${names[(i + r) % n]}"
    "$PY" -m harness.server stop >/dev/null 2>&1 || true
    MODEL="$a" "$PY" -m harness.server start
    MODEL="$a" MODEL_REVISION="$a" "$PY" -m harness.run --config "$tmp/round.yaml" --out "$OUT/speed-$a.jsonl"
  done
done
