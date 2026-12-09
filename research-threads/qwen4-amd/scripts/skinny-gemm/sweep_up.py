"""Patched upstream wvSplitK launcher vs vLLM's current ops.wvSplitK (N<=5) and hipBLASLt, N 1..8, every Qwen4
dense shape. Same timing method as sweep.py."""
import json, math, sys
import torch, torch.nn.functional as F
sys.path.insert(0, "/work/ext2"); sys.path.insert(0, "/src")
import wvsk_upstream as U
from vllm import _custom_ops as ops
SHAPES = [("gdn_in_qkvz", 12288, 2048, 30), ("gdn_out", 2048, 4096, 30), ("qsa_qkv", 9216, 2048, 10), ("qsa_o", 2048, 4096, 10),
          ("indexer_qk", 640, 2048, 10), ("shexp_gate_up", 1024, 2048, 40), ("shexp_down", 2048, 512, 40),
          ("hc_expand", 8192, 256, 81), ("hc_mix", 272, 8192, 80), ("router", 256, 2048, 40), ("shexp_gate", 1, 2048, 40),
          ("gdn_in_ba", 64, 2048, 30), ("x10240", 10240, 2048, 1), ("x256_8192", 256, 8192, 1), ("lm_head", 248320, 2048, 1)]
cu = torch.cuda.get_device_properties(0).multi_processor_count; p = torch.cuda.get_device_properties(0)
out = open(sys.argv[1], "a")
out.write(json.dumps({"kind": "meta", "device": torch.cuda.get_device_name(0), "arch": p.gcnArchName, "pci_bus_id": p.pci_bus_id,
                      "device_count": torch.cuda.device_count(), "cu": cu, "torch": torch.__version__}) + "\n")
def timeit(fn, make, nbytes, reps=20):
    R = max(8, min(1024, math.ceil(2 * 2**30 / nbytes))); cs = [make() for _ in range(R)]
    for c in cs[:3]: fn(c)
    torch.cuda.synchronize(); g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        for c in cs: fn(c)
    torch.cuda.current_stream().wait_stream(s); g.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record()
    for _ in range(reps): g.replay()
    e1.record(); torch.cuda.synchronize(); del g, cs
    return e0.elapsed_time(e1) * 1000 / (R * reps)
for name, M, K, calls in SHAPES:
    torch.manual_seed(0); w = (torch.randn(M, K, device="cuda") * 0.02).bfloat16()
    for N in range(1, 9):
        x = torch.randn(N, K, device="cuda").bfloat16(); ref = x.float() @ w.float().t()
        cands = [("hipblaslt", lambda c: F.linear(x, c)), ("upstream_patched", lambda c: U.wvSplitK(c, x, None, cu))]
        if N <= 5: cands.append(("vllm_image", lambda c: ops.wvSplitK(c, x, cu, None)))
        for kname, fn in cands:
            row = {"kind": "gemm", "shape": name, "M_out": M, "K": K, "N_tokens": N, "calls_per_token": calls, "kernel": kname,
                   "us_per_call": None, "rel_err": None, "error": None}
            try:
                y = fn(w); torch.cuda.synchronize(); row["rel_err"] = float((y.float() - ref).norm() / ref.norm())
                if row["rel_err"] > 0.01: row["error"] = "wrong result"
                else: row["us_per_call"] = timeit(fn, lambda: w.clone(), M * K * 2)
            except Exception as ex:
                row["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
            torch.cuda.empty_cache(); out.write(json.dumps(row) + "\n"); out.flush()
print("DONE", flush=True)
