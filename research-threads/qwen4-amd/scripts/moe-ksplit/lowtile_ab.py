"""lowtile_ab.py OUT.csv ARM ROUND -- aiter#9383 low-tile check: fused_moe time per call, FP8 block 1x128,
for shapes with few stage-1 N tiles (inter 128/256), where main's get_ksplit picks a large split.

ARM=branch runs the PR's get_ksplit as is. ARM=main makes its gfx942 gate miss (get_gfx_runtime patched in
aiter.moev2.segments.defaults only), which leaves main's tile-count heuristic. One process per arm and round,
because AITER caches the per-shape stage choice. Weights random FP8 with random block scales, preshuffled (16, 16);
uniform random distinct top-k routing, fixed seed per (shape, M). Each M is one CUDA graph of NLAYERS calls,
replayed REPLAYS times per sample; median of SAMPLES samples, us per call. Writes the split each arm resolves.
ARM=narrow is a label for the same code path as branch, used when the mounted tree carries the review fix.

Run (one GPU lease, one container per process, arms alternated main/branch/branch/main/main/branch): the
nightly vLLM ROCm image with the AITER worktree on PYTHONPATH and a fresh AITER_JIT_DIR (modules built in
another image do not load: torch ABI). EXTRA_SHAPE="E,topk,inter,model_dim" appends one shape.
"""

import csv
import os
import statistics
import sys

import torch
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe
from aiter.moev2.segments import defaults
from aiter.ops.shuffle import shuffle_weight

out_file, arm, rnd = sys.argv[1], sys.argv[2], int(sys.argv[3])
assert arm in ("main", "branch", "narrow")  # narrow: aiter#9383 after the review fix
if arm == "main":
    defaults.get_gfx_runtime = lambda: "main-heuristic"
    defaults.get_ksplit.cache_clear()

SHAPES = [(128, 8, 128, 2048), (256, 8, 128, 2048), (128, 8, 256, 2048), (128, 8, 256, 4096)]
if os.environ.get("EXTRA_SHAPE"):  # e.g. "256,8,256,7168" (DeepSeek-V3 MoE at TP8)
    SHAPES.append(tuple(int(v) for v in os.environ["EXTRA_SHAPE"].split(",")))
MS = [1, 2, 4, 8, 16]
NLAYERS, REPLAYS, SAMPLES = 8, 20, 7
dev = "cuda"
fp8 = dtypes.fp8


def make_layer(E, inter, D, g):
    w1 = (torch.randn(E, 2 * inter, D, generator=g) * 0.5).to(dev).to(fp8)
    w2 = (torch.randn(E, D, inter, generator=g) * 0.5).to(dev).to(fp8)
    s1 = (torch.rand(E, 2 * inter // 128, D // 128, generator=g) * 0.01 + 0.002).to(dev)
    s2 = (torch.rand(E, D // 128, inter // 128, generator=g) * 0.01 + 0.002).to(dev)
    return shuffle_weight(w1, layout=(16, 16)), shuffle_weight(w2, layout=(16, 16)), s1, s2


new = not os.path.exists(out_file)
with open(out_file, "a", newline="") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["experts", "topk", "inter_dim", "model_dim", "tokens", "arm", "round", "ksplit", "us_per_call_median"])
    for E, topk, inter, D in SHAPES:
        g = torch.Generator().manual_seed(E * 100000 + inter * 10 + D)
        layers = [make_layer(E, inter, D, g) for _ in range(NLAYERS)]
        for m in MS:
            gm = torch.Generator().manual_seed(1000 + m)
            x = (torch.randn(m, D, generator=gm) * 0.5).to(torch.bfloat16).to(dev)
            ids = [torch.stack([torch.randperm(E, generator=gm)[:topk] for _ in range(m)]).to(torch.int32).to(dev)
                   for _ in range(NLAYERS)]
            wts = [torch.softmax(torch.randn(m, topk, generator=gm), -1).float().to(dev) for _ in range(NLAYERS)]

            def step():
                return [fused_moe(x, w1, w2, wts[i], ids[i], activation=ActivationType.Silu,
                                  quant_type=QuantType.per_1x128, w1_scale=s1, w2_scale=s2)
                        for i, (w1, w2, s1, s2) in enumerate(layers)]

            step()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                step()
            graph.replay()
            torch.cuda.synchronize()
            per_call = []
            for _ in range(SAMPLES):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(REPLAYS):
                    graph.replay()
                b.record()
                torch.cuda.synchronize()
                per_call.append(a.elapsed_time(b) * 1000 / (REPLAYS * NLAYERS))
            padded = 1 << (m - 1).bit_length()
            ks = defaults.get_ksplit(padded, topk, E, inter, D, QuantType.per_1x128)
            w.writerow([E, topk, inter, D, m, arm, rnd, ks, round(statistics.median(per_call), 2)])
            fh.flush()
        del layers
        torch.cuda.empty_cache()
