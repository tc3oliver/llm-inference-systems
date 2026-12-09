"""wvSplitK N 1..16 tile sweep vs hipBLASLt on the Qwen4 trunk shapes (bf16, gfx942). Timing as in
skinny_gemm.py: HIP graph over weight copies spanning >= 2 GiB (cold MALL), 20 replays."""
import json, math, sys
import torch, torch.nn.functional as F
sys.path.insert(0, "/work/ext")
import wvsk_sweep as W
from vllm import _custom_ops as ops

SHAPES = [("gdn_in_qkvz", 12288, 2048, 30), ("gdn_out", 2048, 4096, 30), ("qsa_qkv", 9216, 2048, 10),
          ("qsa_o", 2048, 4096, 10), ("indexer_qk", 640, 2048, 10), ("shexp_gate_up", 1024, 2048, 40),
          ("shexp_down", 2048, 512, 40)]
import os
if os.environ.get("SHAPESET") == "2":
    SHAPES = [("hc_expand", 8192, 256, 81), ("hc_mix", 272, 8192, 80), ("router", 256, 2048, 40),
              ("shexp_gate", 1, 2048, 40), ("gdn_in_ba", 64, 2048, 30), ("x10240", 10240, 2048, 1),
              ("x256_8192", 256, 8192, 1), ("lm_head", 248320, 2048, 1)]
NS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16]
TILES = [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (4, 1)]
cu = torch.cuda.get_device_properties(0).multi_processor_count
p = torch.cuda.get_device_properties(0)
out = open(sys.argv[1], "a")
meta = {"kind": "meta", "device": torch.cuda.get_device_name(0), "arch": p.gcnArchName, "pci_bus_id": p.pci_bus_id,
        "device_count": torch.cuda.device_count(), "cu": cu, "torch": torch.__version__}
out.write(json.dumps(meta) + "\n"); print(meta, flush=True)

def timeit(fn, make, nbytes, reps=20):
    R = max(8, min(1024, math.ceil(2 * 2**30 / nbytes)))
    cs = [make() for _ in range(R)]
    for c in cs[:3]: fn(c)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        for c in cs: fn(c)
    torch.cuda.current_stream().wait_stream(s); g.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps): g.replay()
    e1.record(); torch.cuda.synchronize()
    del g, cs
    return e0.elapsed_time(e1) * 1000 / (R * reps)

for name, M, K, calls in SHAPES:
    torch.manual_seed(0)
    w = (torch.randn(M, K, device="cuda") * 0.02).bfloat16()
    for N in NS:
        x = torch.randn(N, K, device="cuda").bfloat16()
        ref = x.float() @ w.float().t()
        cands = [("hipblaslt", None, lambda c: F.linear(x, c))]
        if N <= 5:
            cands.append(("vllm_wvsplitk", None, lambda c: ops.wvSplitK(c, x, cu, None)))
        for yt, un in TILES:
            cands.append((f"wvsk_y{yt}u{un}", (yt, un), lambda c, yt=yt, un=un: W.wvsk(c, x, cu, yt, un, 0)))
        for kname, tile, fn in cands:
            row = {"kind": "gemm", "shape": name, "M_out": M, "K": K, "N_tokens": N, "calls_per_token": calls,
                   "kernel": kname, "us_per_call": None, "rel_err": None, "error": None}
            try:
                y = fn(w); torch.cuda.synchronize()
                row["rel_err"] = float((y.float() - ref).norm() / ref.norm())
                if row["rel_err"] > 0.01:
                    row["error"] = "wrong result"
                else:
                    row["us_per_call"] = timeit(fn, lambda: w.clone(), M * K * 2)
            except Exception as ex:
                row["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
            torch.cuda.empty_cache()
            out.write(json.dumps(row) + "\n"); out.flush()
        best = {}
print("DONE", flush=True)
