#!/usr/bin/env bash
# ple-memory-pressure.md: oQ4h-hc8 and oQ3.5h-hc8 with SSD N-gram Offload, free vs memory pressure, three rounds,
# arm order alternating each round. A vm_stat sampler runs throughout.
#   OUT_DIR          where the jsonl files go
#   REV_H / REV_35H  model revisions of oQ4h-hc8 and oQ3.5h-hc8
#   PY               a python with numpy for the memory hog (the repository's .venv has it)
# The other OMLX_* env must point at the research server; it must be stopped when this starts.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; cfg="$here/../config/07-ple-pressure.yaml"
tmp="$(mktemp -d)"; hog=""; vms=""
cleanup() { [[ -n $hog ]] && kill "$hog" 2>/dev/null; [[ -n $vms ]] && kill "$vms" 2>/dev/null
  uv run python -m harness.server stop >/dev/null 2>&1 || true; rm -rf "$tmp"; }
trap cleanup EXIT
mkdir -p "$OUT_DIR"
uv run python "$here/ple-pressure/vmsample.py" "$OUT_DIR/vmstat.jsonl" & vms=$!

# model : memory guard GB : pressure GB : revision
for spec in "Qwen4-35B-A3B-oQ4h-hc8-mtp:32:16:$REV_H" "Qwen4-35B-A3B-oQ3.5h-hc8-mtp:21:32:$REV_35H"; do
  IFS=: read -r m cap gb rev <<<"$spec"
  for r in 0 1 2; do
    uv run python - "$cfg" "$r" "$tmp/round.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
for x in c["cells"]:
    x["repeat_offset"] = int(sys.argv[2])
yaml.safe_dump(c, open(sys.argv[3], "w"), sort_keys=False)
PY
    if (( r % 2 == 0 )); then order="free pressure"; else order="pressure free"; fi
    for arm in $order; do
      uv run python -m harness.server stop >/dev/null 2>&1 || true
      OMLX_MEMORY_GUARD_GB=$cap uv run python -m harness.server start >/dev/null
      if [[ $arm == pressure ]]; then
        "$PY" -I "$here/ple-pressure/hog.py" "$gb" > "$tmp/hog.out" 2>&1 & hog=$!
        until grep -q ready "$tmp/hog.out"; do kill -0 "$hog" 2>/dev/null || { echo "hog failed"; exit 1; }; sleep 2; done
      fi
      echo "$(date +%s) start $m $arm round $r" >> "$OUT_DIR/arms.log"
      OMLX_MEMORY_GUARD_GB=$cap MODEL=$m MODEL_REVISION="$rev-$arm" uv run python -m harness.run \
        --config "$tmp/round.yaml" --out "$OUT_DIR/pressure-$arm-$m.jsonl"
      echo "$(date +%s) end $m $arm round $r" >> "$OUT_DIR/arms.log"
      if [[ -n $hog ]]; then kill "$hog"; wait "$hog" 2>/dev/null || true; hog=""; fi
    done
  done
done
