"""Time vLLM's ROCm dense-GEMM dispatch (`rocm_unquantized_gemm_impl`) of whichever vLLM tree is first on
PYTHONPATH, on Qwen4's decode GEMM shapes at 1-8 rows, bf16. Run once per tree (full builds) in the same
container session; the per-step total weights each shape by its calls per decode step.

Usage: python dispatch_bench.py OUT.jsonl LABEL
Each shape is timed as a CUDA graph of 20 back-to-back calls (replayed 50 times, 5 rounds, median),
so launch overhead matches the served model, which runs decode under graphs.
Rows: label, n, out (weight rows), in (K), calls_per_step, us (median per call), path (wvSplitK or other),
max_abs_err (against torch.nn.functional.linear on the same inputs).
"""
import json
import statistics
import sys

import torch
from vllm.model_executor.layers import utils

# (out, in, calls per decode step), from data/raw/skinny-gemm/gemm-shapes-mtp0.jsonl (485 launches per step)
SHAPES = [(8192, 256, 81), (272, 8192, 80), (2048, 4096, 40), (1024, 2048, 40), (2048, 512, 40),
          (1, 2048, 40), (256, 2048, 40), (12288, 2048, 30), (64, 2048, 30), (9216, 2048, 10),
          (640, 2048, 10), (248320, 2048, 1), (10240, 2048, 1), (256, 8192, 1)]
ROWS = range(1, 9)
INNER, REPLAYS, ROUNDS = 20, 50, 5

out_path, label = sys.argv[1], sys.argv[2]
torch.manual_seed(0)


def path_of(x, w):
    """Which kernel the dispatch picks: count wvSplitK calls during one eager call."""
    import vllm._custom_ops as ops
    seen = []
    real = ops.wvSplitK
    ops.wvSplitK = lambda *a, **k: (seen.append(1), real(*a, **k))[1]
    try:
        utils.rocm_unquantized_gemm_impl(x, w, None)
    finally:
        ops.wvSplitK = real
    return "wvSplitK" if seen else "other"


rows = []
for (m, k, cps) in SHAPES:
    w = (torch.rand(m, k, device="cuda", dtype=torch.bfloat16) * 2 - 1) * (2 / k) ** 0.5
    for n in ROWS:
        x = (torch.rand(n, k, device="cuda", dtype=torch.bfloat16) * 2 - 1) * (2 / k) ** 0.5
        ref = torch.nn.functional.linear(x, w)
        y = utils.rocm_unquantized_gemm_impl(x, w, None)
        err = (y.float() - ref.float()).abs().max().item()
        p = path_of(x, w)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                utils.rocm_unquantized_gemm_impl(x, w, None)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(INNER):
                utils.rocm_unquantized_gemm_impl(x, w, None)
        per = []
        for _ in range(ROUNDS):
            g.replay()
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(REPLAYS):
                g.replay()
            b.record()
            torch.cuda.synchronize()
            per.append(a.elapsed_time(b) * 1000 / (REPLAYS * INNER))
        rows.append({"label": label, "n": n, "out": m, "in": k, "calls_per_step": cps,
                     "us": round(statistics.median(per), 3), "path": p, "max_abs_err": err})
        del g
with open(out_path, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
for n in ROWS:
    tot = sum(r["us"] * r["calls_per_step"] for r in rows if r["n"] == n)
    print(f"{label} n={n} dense_gemm_us_per_step={tot:.1f}")
