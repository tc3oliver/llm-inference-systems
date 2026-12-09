# Measured overlay

The `utils.py` overlay used by `e2e_ab.sh` and `gsm8k_ab.sh` is a runtime patch, so it lives in the vLLM fork,
not here:

- repository: `tc3oliver/vllm`
- branch: `research/qwen4-gfx942-wvsplitk-overlay`
- commit: `ba9e2626801f9fcb5b00815bb3d91cabe8e5f77f`, one commit on upstream `5aea30579ad6`
- file: `vllm/model_executor/layers/utils.py`, sha256 prefix `b6d316ac9d42b22a` (the value recorded in each
  e2e run's `meta`)

The image the overlay was mounted over ships `utils.py` byte-identical to upstream `5aea30579ad6`, so the commit's
diff is exactly the measured change. It is off unless `VLLM_Q4_SKINNY=1` and calls the standalone kernel build
from `wvsk_sweep.cu` mounted at `/wvsk`.

The upstreamable form of the change is a separate branch, `rocm/gfx942-wvsplitk-6to16`; see `../../wvsplitk-m8.md`.
