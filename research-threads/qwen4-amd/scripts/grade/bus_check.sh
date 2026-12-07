#!/usr/bin/env bash
# Inside a gpu-lease: confirm the container built from $GPU_DOCKER_ARGS sees exactly the leased GPU.
# Prints "BUSCHECK ok <count> <pci_bus_id hex> <bdf>" or exits non-zero.
set -euo pipefail
image=${IMAGE:-vllm/vllm-openai-rocm:qwen4-gfx942}
idx=${GPU_LEASE_IDS:?run under gpu-lease}
[[ "$idx" =~ ^[0-9]+$ ]] || { echo "one GPU expected, got $idx" >&2; exit 2; }
bdf=$(amd-smi list | awk -v g="GPU: $idx" '$0==g{f=1;next} f&&/BDF:/{print tolower($2); exit}')
want=$((16#$(echo "$bdf" | cut -d: -f2)))
got=$(docker run --rm $GPU_DOCKER_ARGS --group-add video --entrypoint python3 "$image" -c \
  'import torch;p=torch.cuda.get_device_properties(0);print(torch.cuda.device_count(),p.pci_bus_id)' 2>/dev/null | tail -1)
read -r n bus <<<"$got"
[[ "$n" == 1 && "$bus" == "$want" ]] || { echo "BUSCHECK fail: count=$n bus=$bus want=$want ($bdf)" >&2; exit 3; }
echo "BUSCHECK ok $n $(printf '%02x' "$bus") $bdf"
