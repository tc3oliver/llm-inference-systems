#!/usr/bin/env bash
# ple-precision.md speed gate: N arms, three rounds of config/ple-precision-speed.yaml, arm order
# rotating left by one each round (matched in time). The research server (OMLX_* env) must be
# stopped on entry; it must list every arm in OMLX_MODEL_DIR.
#   ARMS     space-separated model ids        OUT_DIR   where <arm>.jsonl go
#   REV_<n>  not used; MODEL_REVISION is set to "local-<arm>"
set -euo pipefail
cfg="$(dirname "$0")/../config/ple-precision-speed.yaml"
read -ra arms <<<"$ARMS"; n=${#arms[@]}
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"; uv run python -m harness.server stop >/dev/null 2>&1 || true' EXIT
uv run python -m harness.server start
for r in 0 1 2; do
  uv run python - "$cfg" "$r" "$tmp/round.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
c["cells"] = [x for x in c["cells"] if x["repeat_offset"] == int(sys.argv[2])]
yaml.safe_dump(c, open(sys.argv[3], "w"), sort_keys=False)
PY
  for ((i = 0; i < n; i++)); do
    m=${arms[(r + i) % n]}
    MODEL="$m" MODEL_REVISION="local-$m" uv run python -m harness.run --config "$tmp/round.yaml" --out "$OUT_DIR/$m.jsonl"
  done
done
