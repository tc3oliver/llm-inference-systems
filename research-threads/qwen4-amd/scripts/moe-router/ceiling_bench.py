"""ceiling_bench.py OUT.jsonl -- graph-replayed cost of the AITER decode MoE glue kernels on gfx942 (FP8 block path).

Per layer, in the order AITER's fused_moe issues them with AITER on (kernel-profile.md, decode:1):
  gate  aiter.ops.topk.topk_gating   router logits [M, 256] -> top-8 ids/weights (softmax, renorm)
  sort  aiter.fused_moe.moe_sorting   ids/weights -> sorted ids, expert ids, num valid, moe_buf (block_m 16)
  q1    per_1x128 FP8 quant of the MoE input [M, 2048]
  q2    per_1x128 FP8 quant of the stage-2 input [M*8, 512]
Each variant is one CUDA graph of NL=40 layer instances (distinct buffers), replayed; median us per layer.
Variants: each kernel alone, the full chain, and a floor (one 1-element add per layer) for the per-kernel boundary cost.
The fusion ceiling for a subset S is sum(S) - max(S): a fused kernel is assumed to cost at least its largest part.
"""

import json
import os
import statistics
import sys

import torch
from aiter import QuantType, dtypes, get_hip_quant
from aiter.fused_moe import moe_sorting
from aiter.ops.topk import topk_gating

out_file = sys.argv[1]
E, TOPK, D, INTER, NL = 256, 8, 2048, 512, 40
REPLAYS, ROUNDS = 50, 9
dev = "cuda"
quant = get_hip_quant(QuantType.per_1x128)
fp8 = dtypes.fp8
torch.manual_seed(0)


def bufs(m):
    L = []
    for _ in range(NL):
        L.append(
            {
                "logits": torch.randn(m, E, device=dev, dtype=torch.bfloat16),
                "w": torch.empty(m, TOPK, device=dev, dtype=torch.float32),
                "ids": torch.empty(m, TOPK, device=dev, dtype=torch.int32),
                "x": torch.randn(m, D, device=dev, dtype=torch.bfloat16),
                "a2": torch.randn(m * TOPK, INTER, device=dev, dtype=torch.bfloat16),
                "one": torch.zeros(1, device=dev),
            }
        )
    return L


def k_gate(b):
    topk_gating(b["w"], b["ids"], b["logits"], need_renorm=True, score_func="softmax")


def k_sort(b):
    moe_sorting(b["ids"], b["w"], E, D, torch.bfloat16, 16)


def k_q1(b):
    quant(b["x"], quant_dtype=fp8)


def k_q2(b):
    quant(b["a2"], quant_dtype=fp8, num_rows_factor=TOPK)


def k_floor(b):
    b["one"].add_(1.0)


VARIANTS = {
    "floor": [k_floor],
    "gate": [k_gate],
    "sort": [k_sort],
    "q1": [k_q1],
    "q2": [k_q2],
    "gate+sort": [k_gate, k_sort],
    "gate+sort+q1": [k_gate, k_sort, k_q1],
    "chain": [k_gate, k_sort, k_q1, k_q2],
}

with open(out_file, "a") as fh:
    for m in [int(v) for v in os.environ.get("MS", "1 8 32").split()]:
        L = bufs(m)
        for b in L:  # valid ids for sort-alone variants
            k_gate(b)
        torch.cuda.synchronize()
        for name, ks in VARIANTS.items():

            def step(ks=ks, L=L):
                for b in L:
                    for k in ks:
                        k(b)

            step()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                step()
            g.replay()
            torch.cuda.synchronize()
            t = []
            for _ in range(ROUNDS):
                a, z = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                for _ in range(REPLAYS):
                    g.replay()
                z.record()
                torch.cuda.synchronize()
                t.append(a.elapsed_time(z) * 1000 / (REPLAYS * NL))
            row = {
                "m": m,
                "variant": name,
                "kernels_per_layer": len(ks),
                "us_per_layer": round(statistics.median(t), 3),
                "us_min": round(min(t), 3),
                "us_max": round(max(t), 3),
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(row, flush=True)
            del g
