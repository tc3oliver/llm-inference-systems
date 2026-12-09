"""Compile+run vLLM's Triton fused_moe_kernel for ONE config on Qwen4-35B-A3B's TP1 MoE shape
(E256, top-8, hidden 2048, N=1024 (2x512), FP8 fnuz w8a8, block [128,128]) and report.
usage: triton_abort_repro.py M BM BN BK GM WARPS WAVES OUT_JSONL
Run one config per process: an LLVM abort kills the process (rc 134), which the driver records."""
import importlib.util, json, sys, os
M, BM, BN, BK, GM, W, WV = map(int, sys.argv[1:8]); out = sys.argv[8]
spec = importlib.util.spec_from_file_location("bm", "/work/scripts/benchmark_moe.image-qwen4.py")
bm = importlib.util.module_from_spec(spec); spec.loader.exec_module(bm)
import torch, triton
torch.set_default_device("cuda")  # as BenchmarkWorker does
cfg = {"BLOCK_SIZE_M": BM, "BLOCK_SIZE_N": BN, "BLOCK_SIZE_K": BK, "GROUP_SIZE_M": GM,
       "num_warps": W, "num_stages": 2, "waves_per_eu": WV}
rec = {"M": M, "config": cfg, "triton": triton.__version__, "torch": torch.__version__,
       "device": torch.cuda.get_device_name(0), "status": None, "kernel_us": None}
try:
    t = bm.benchmark_config(cfg, M, 256, 1024, 2048, 8, torch.bfloat16, True, False,
                            num_iters=2, block_quant_shape=[128, 128])
    rec.update(status="ok", kernel_us=t)
except Exception as e:
    rec.update(status=f"exception: {type(e).__name__}: {str(e)[:300]}")
open(out, "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec))
