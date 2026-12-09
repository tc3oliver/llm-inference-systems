"""gate_bench.py OUT.jsonl -- router top-k kernels at decode, graph-replayed, 40 instances: AITER topk_gating (what vLLM
uses on gfx942 with AITER on), AITER topk_softmax, vLLM's own topk_softmax (_moe_C), and the 1-element floor."""

import json
import statistics
import sys

import aiter
import torch
import vllm._custom_ops as vops
from aiter.ops.topk import topk_gating

E, TOPK, NL, REPLAYS, ROUNDS = 256, 8, 40, 50, 9
dev = "cuda"


def run(m, fn):
    torch.manual_seed(m)
    L = [
        {
            "lg": torch.randn(m, E, device=dev, dtype=torch.bfloat16),
            "w": torch.empty(m, TOPK, device=dev),
            "i": torch.empty(m, TOPK, device=dev, dtype=torch.int32),
            "t": torch.empty(m, TOPK, device=dev, dtype=torch.int32),
            "one": torch.zeros(1, device=dev),
        }
        for _ in range(NL)
    ]
    step = lambda: [fn(b) for b in L]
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
        [g.replay() for _ in range(REPLAYS)]
        z.record()
        torch.cuda.synchronize()
        t.append(a.elapsed_time(z) * 1000 / (REPLAYS * NL))
    return L, statistics.median(t)


V = {
    "floor": lambda b: b["one"].add_(1.0),
    "aiter_topk_gating": lambda b: topk_gating(
        b["w"], b["i"], b["lg"], need_renorm=True, score_func="softmax"
    ),
    "aiter_topk_softmax": lambda b: aiter.topk_softmax(
        b["w"], b["i"], b["t"], b["lg"], True
    ),
    "vllm_topk_softmax": lambda b: vops.topk_softmax(
        b["w"], b["i"], b["t"], b["lg"], True
    ),
}
with open(sys.argv[1], "a") as fh:
    for m in (1, 8, 32):
        ref = None
        for name, fn in V.items():
            try:
                L, us = run(m, fn)
                same = None
                if name != "floor":
                    ids = torch.sort(L[0]["i"].long(), 1).values
                    ref = ids if ref is None else ref
                    same = bool(torch.equal(ids, ref))
                row = {
                    "m": m,
                    "variant": name,
                    "us_per_call": round(us, 3),
                    "ids_match_topk_gating": same,
                }
            except (RuntimeError, ValueError, TypeError) as e:
                row = {
                    "m": m,
                    "variant": name,
                    "us_per_call": None,
                    "error": type(e).__name__ + ": " + str(e)[:200],
                }
            fh.write(json.dumps(row) + "\n")
            print(row, flush=True)
