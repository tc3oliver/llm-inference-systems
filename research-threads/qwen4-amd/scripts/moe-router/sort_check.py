"""sort_check.py OUT.jsonl -- FlyDSL vs default (opus) MoE sort on gfx942, Qwen4 MoE shape (E256, top-8, D2048, FP8 1x128).

Per M: (1) the two sorts' outputs as sets: num_valid_ids, per-block expert id, and the multiset of
(packed token/slot id, weight) per expert; moe_buf zeroed. (2) aiter.fused_moe output with each sort (module flag
toggled in one process), max abs difference and the same with the default sort run twice (atomic-order floor).
"""

import json
import sys

import aiter.fused_moe as fm
import torch
from aiter import ActivationType, QuantType, dtypes
from aiter.ops.shuffle import shuffle_weight

out_file = sys.argv[1]
E, TOPK, INTER, D, BM = 256, 8, 512, 2048, 16
dev = "cuda"
torch.manual_seed(0)
w1 = shuffle_weight(
    (torch.randn(E, 2 * INTER, D, device=dev) * 0.5).to(dtypes.fp8), layout=(16, 16)
)
w2 = shuffle_weight(
    (torch.randn(E, D, INTER, device=dev) * 0.5).to(dtypes.fp8), layout=(16, 16)
)
s1 = torch.rand(E, 2 * INTER // 128, D // 128, device=dev) * 0.01 + 0.002
s2 = torch.rand(E, D // 128, INTER // 128, device=dev) * 0.01 + 0.002


def sort(ids, w, flydsl):
    fm._USE_FLYDSL_MOE_SORTING = flydsl
    buf = torch.full((ids.shape[0], D), 7.0, device=dev, dtype=torch.bfloat16)
    r = fm.moe_sorting(ids, w, E, D, torch.bfloat16, BM, output=buf)
    sorted_ids, sorted_w, sorted_eids, nvalid, moe_buf = r[:5]
    torch.cuda.synchronize()
    n = int(nvalid[0])
    groups = {}
    for blk in range(n // BM):
        e = int(sorted_eids[blk])
        for j in range(blk * BM, (blk + 1) * BM):
            sid = int(sorted_ids[j])
            tok = sid & 0xFFFFFF
            if tok < ids.shape[0]:
                groups.setdefault(e, []).append((sid, round(float(sorted_w[j]), 6)))
    return n, {e: sorted(v) for e, v in groups.items()}, float(moe_buf.abs().max())


def moe(x, ids, w, flydsl):
    fm._USE_FLYDSL_MOE_SORTING = flydsl
    return fm.fused_moe(
        x,
        w1,
        w2,
        w,
        ids,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x128,
        w1_scale=s1,
        w2_scale=s2,
    )


with open(out_file, "a") as fh:
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32):
        g = torch.Generator(device="cpu").manual_seed(m)
        ids = (
            torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(m)])
            .to(torch.int32)
            .to(dev)
        )
        w = torch.softmax(torch.randn(m, TOPK, generator=g), -1).float().to(dev)
        x = (torch.randn(m, D, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        n0, g0, z0 = sort(ids, w, False)
        n1, g1, z1 = sort(ids, w, True)
        ref, ref2, fly = (
            moe(x, ids, w, False),
            moe(x, ids, w, False),
            moe(x, ids, w, True),
        )
        row = {
            "m": m,
            "num_valid_default": n0,
            "num_valid_flydsl": n1,
            "groups_equal": g0 == g1,
            "moe_buf_max_default": z0,
            "moe_buf_max_flydsl": z1,
            "moe_out_maxabs_default_vs_default": float((ref - ref2).abs().max()),
            "moe_out_maxabs_flydsl_vs_default": float((fly - ref).abs().max()),
            "moe_out_absmean": float(ref.float().abs().mean()),
        }
        fh.write(json.dumps(row) + "\n")
        print(row, flush=True)
