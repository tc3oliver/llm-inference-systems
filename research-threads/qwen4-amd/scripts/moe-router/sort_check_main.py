"""sort_check_main.py OUT.jsonl -- AITER main tree: the sort dispatch as shipped ("auto") vs Opus forced, on gfx942.

Same shape and checks as sort_check.py (E256, top-8, D2048, FP8 1x128): per M, the per-expert multisets of
(packed token/slot id, weight), valid counts, moe_buf zeroing, and aiter.fused_moe output against Opus next to
Opus-vs-Opus (atomic-order floor). Opus is forced with the module's AITER_MOE_SORT_BACKEND global, which the
one-shot rule respects; "auto" is whatever the tree under test dispatches. Also records the rule's decision per M.
"""

import json
import sys

import aiter.fused_moe as fm
import aiter.moev2.segments.sort as sm
import torch
from aiter import ActivationType, QuantType, dtypes
from aiter.ops.shuffle import shuffle_weight

out_file = sys.argv[1]
E, TOPK, INTER, D, BM = 256, 8, 512, 2048, 16
dev = "cuda"
torch.manual_seed(0)
w1 = shuffle_weight((torch.randn(E, 2 * INTER, D, device=dev) * 0.5).to(dtypes.fp8), layout=(16, 16))
w2 = shuffle_weight((torch.randn(E, D, INTER, device=dev) * 0.5).to(dtypes.fp8), layout=(16, 16))
s1 = torch.rand(E, 2 * INTER // 128, D // 128, device=dev) * 0.01 + 0.002
s2 = torch.rand(E, D // 128, INTER // 128, device=dev) * 0.01 + 0.002
rule = getattr(sm, "_flydsl_oneshot_decode_sort", None)


def arm(name):
    sm._MOE_SORT_BACKEND = "opus" if name == "opus" else "auto"


def sort(ids, w, name):
    arm(name)
    buf = torch.full((ids.shape[0], D), 7.0, device=dev, dtype=torch.bfloat16)
    sorted_ids, sorted_w, sorted_eids, nvalid, moe_buf = sm.moe_sorting(ids, w, E, D, torch.bfloat16, BM, output=buf)[:5]
    torch.cuda.synchronize()
    n = int(nvalid[0])
    groups = {}
    for blk in range(n // BM):
        e = int(sorted_eids[blk])
        for j in range(blk * BM, (blk + 1) * BM):
            sid = int(sorted_ids[j])
            if (sid & 0xFFFFFF) < ids.shape[0]:
                groups.setdefault(e, []).append((sid, round(float(sorted_w[j]), 6)))
    return n, {e: sorted(v) for e, v in groups.items()}, float(moe_buf.abs().max())


def moe(x, ids, w, name):
    arm(name)
    return fm.fused_moe(
        x, w1, w2, w, ids, activation=ActivationType.Silu, quant_type=QuantType.per_1x128, w1_scale=s1, w2_scale=s2
    )


with open(out_file, "a") as fh:
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 17, 24, 32):
        g = torch.Generator(device="cpu").manual_seed(m)
        ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(m)]).to(torch.int32).to(dev)
        w = torch.softmax(torch.randn(m, TOPK, generator=g), -1).float().to(dev)
        x = (torch.randn(m, D, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        arm("auto")
        takes_flydsl = bool(rule(ids, E, BM, None, None)) if rule else False
        n0, g0, z0 = sort(ids, w, "opus")
        n1, g1, z1 = sort(ids, w, "auto")
        ref, ref2, cand = moe(x, ids, w, "opus"), moe(x, ids, w, "opus"), moe(x, ids, w, "auto")
        row = {
            "m": m,
            "rule_takes_flydsl": takes_flydsl,
            "num_valid_opus": n0,
            "num_valid_auto": n1,
            "groups_equal": g0 == g1,
            "moe_buf_max_opus": z0,
            "moe_buf_max_auto": z1,
            "moe_out_maxabs_opus_vs_opus": float((ref - ref2).abs().max()),
            "moe_out_maxabs_auto_vs_opus": float((cand - ref).abs().max()),
            "moe_out_absmean": float(ref.float().abs().mean()),
        }
        fh.write(json.dumps(row) + "\n")
        print(row, flush=True)
