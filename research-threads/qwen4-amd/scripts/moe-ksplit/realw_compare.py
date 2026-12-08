"""realw_compare.py OUT_PT TAG -- task #46. AITER fused_moe (FP8 block 1x128, CK 2-stage) on REAL Qwen4-35B-A3B-FP8
expert weights (layers 0/20/39) and REAL captured MoE-input activations, against an fp32 dequantized torch reference.

Weights: checkpoint E4M3FN block-128 weights, converted to E4M3FNUZ for gfx942 as vLLM does (same bits, 0x80 -> 0,
scale x2), preshuffled (16, 16). Routing: softmax of the captured router logits, top-8, renormalized. Rows: M in
1,2,4,8,16 drawn from the captured decode rows (and prefill rows), TRIALS draws each; each draw is run REPS times.
Saves per (layer, source, M, trial): the REPS outputs (bf16) and the fp32 reference. The split each arm picks per M is in its log (AITER prints it per shape)."""
import json
import os
import sys

import aiter
import torch
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import fused_moe
from aiter.ops.shuffle import shuffle_weight
from safetensors import safe_open

out_pt, tag = sys.argv[1], sys.argv[2]
MDIR = "/model"; E, TOPK, I, D = 256, 8, 512, 2048
LAYERS = [0, 20, 39]; MS = [1, 2, 4, 8, 16]; TRIALS = int(os.environ.get("TRIALS", "8")); REPS = 3
dev = "cuda"
with open(f"{MDIR}/model.safetensors.index.json") as fh:
    wmap = json.load(fh)["weight_map"]
handles = {}
def get(name):
    f = wmap[name]
    if f not in handles:
        handles[f] = safe_open(f"{MDIR}/{f}", framework="pt", device="cpu")
    return handles[f].get_tensor(name)

def to_fnuz(w, s):
    b = w.view(torch.int8).clone(); b[b == -128] = 0
    return b.view(dtypes.fp8), s.float() * 2.0

acts = torch.load("/x/acts.pt")
res = {"tag": tag, "aiter_file": aiter.fused_moe.__file__, "rows": []}
outs = {}
for L in LAYERS:
    p = f"model.language_model.layers.{L}.mlp.experts"
    g = [get(f"{p}.{e}.gate_proj.weight") for e in range(E)]; u = [get(f"{p}.{e}.up_proj.weight") for e in range(E)]
    dn = [get(f"{p}.{e}.down_proj.weight") for e in range(E)]
    gs = [get(f"{p}.{e}.gate_proj.weight_scale_inv") for e in range(E)]; us = [get(f"{p}.{e}.up_proj.weight_scale_inv") for e in range(E)]
    ds = [get(f"{p}.{e}.down_proj.weight_scale_inv") for e in range(E)]
    w1fn = torch.stack([torch.cat([a, b]) for a, b in zip(g, u)]).to(dev)      # [E, 2I, D] e4m3fn
    s1 = torch.stack([torch.cat([a, b]) for a, b in zip(gs, us)]).to(dev)      # [E, 2I/128, D/128]
    w2fn = torch.stack(dn).to(dev); s2 = torch.stack(ds).to(dev)              # [E, D, I], [E, D/128, I/128]
    W1D = (w1fn.float().view(E, 2*I//128, 128, D//128, 128) * s1.float()[:, :, None, :, None]).reshape(E, 2*I, D)
    W2D = (w2fn.float().view(E, D//128, 128, I//128, 128) * s2.float()[:, :, None, :, None]).reshape(E, D, I)
    w1, s1u = to_fnuz(w1fn, s1); w2, s2u = to_fnuz(w2fn, s2)
    w1 = shuffle_weight(w1, layout=(16, 16)); w2 = shuffle_weight(w2, layout=(16, 16))
    for src in ("decode", "prefill"):
        X = acts[f"L{L}-{src}"]["x"]; LG = acts[f"L{L}-{src}"]["logits"]
        gen = torch.Generator().manual_seed(4600 + L)
        for M in MS:
            for t in range(TRIALS):
                rows = torch.randperm(X.shape[0], generator=gen)[:M]
                x = X[rows].to(dev); lg = LG[rows].to(dev)
                pr = torch.softmax(lg, -1); wt, ids = pr.topk(TOPK, -1); wt = (wt / wt.sum(-1, keepdim=True)).float(); ids = ids.to(torch.int32)
                ref = torch.zeros(M, D, device=dev)
                for r in range(M):
                    for j in range(TOPK):
                        e = int(ids[r, j]); h = W1D[e] @ x[r].float(); a = torch.nn.functional.silu(h[:I]) * h[I:]
                        ref[r] += wt[r, j] * (W2D[e] @ a)
                ys = [fused_moe(x, w1, w2, wt, ids, activation=ActivationType.Silu, quant_type=QuantType.per_1x128,
                                w1_scale=s1u, w2_scale=s2u).float() for _ in range(REPS)]
                torch.cuda.synchronize()
                outs[(L, src, M, t)] = (torch.stack(ys).to(torch.bfloat16).cpu(), ref.cpu())
                y = ys[0]
                res["rows"].append({"layer": L, "src": src, "M": M, "trial": t,
                    "max_abs": (y - ref).abs().max().item(), "rel_l2": ((y - ref).norm() / ref.norm()).item(),
                    "ref_rms": ref.pow(2).mean().sqrt().item(), "x_rms": x.float().pow(2).mean().sqrt().item(),
                    "rep_max_abs": max((ys[k] - ys[0]).abs().max().item() for k in range(1, REPS)),
                    "finite": bool(torch.isfinite(torch.stack(ys)).all())})
        print(tag, L, "done", flush=True)
    del w1fn, w2fn, W1D, W2D, w1, w2
    torch.cuda.empty_cache()
torch.save(outs, out_pt)
with open(out_pt.replace(".pt", ".json"), "w") as fh:
    json.dump(res, fh)
print("saved", out_pt, len(res["rows"]))
