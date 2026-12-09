"""shared_gate_ceiling.py OUT.jsonl -- graph-replayed cost of the shared-expert tail of a decode MoE layer on gfx942.

Official checkpoint, default path: the BF16 shared expert runs `Qwen3MoeMLP.forward`:
  act   h = silu(gate_up[:, :512]) * gate_up[:, 512:]          (one Triton kernel from the compiler)
  gate  g = x @ Wg^T, [M, 2048] x [2048, 1]                     (ReplicatedLinear, vendor GEMM)
  sig   s = sigmoid(g)                                          (ATen)
  mul   out = s * out                                           (ATen; `out` is the shared down-projection result)
The two big GEMMs (gate_up, down) are not in this file: no variant changes them.
Variants are CUDA graphs of NL=40 layer instances (distinct buffers), median us per layer, like moe-router's ceiling_bench.py.
  (gate GEMV: GATE=vllm uses torch.ops.vllm.rocm_unquantized_gemm, the op ReplicatedLinear dispatches to on ROCm; GATE=torch uses F.linear)
  default      act, gate, sig, mul               4 launches
  fused_gate   act, rowfused(gate+sig+mul)       2 launches   (what vllm#43190 does)
  fold         act_gate: sigmoid(x.wg) folded into act, so the down GEMM output is already gated   1 launch
  floor        one 1-element add
`fold` is exact in real arithmetic because the gate is one scalar per row and the down projection is linear; the rounding
differs, and the error check at the end of the file compares all three to an fp32 reference.
"""
import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

out_file = sys.argv[1]
D, INTER, NL = 2048, 512, 40
REPLAYS, ROUNDS = 50, 9
dev = "cuda"
torch.manual_seed(0)


@triton.jit
def _act(gu_ptr, h_ptr, stride_gu, stride_h, N: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, N)
    a = tl.load(gu_ptr + r * stride_gu + c).to(tl.float32)
    b = tl.load(gu_ptr + r * stride_gu + N + c).to(tl.float32)
    tl.store(h_ptr + r * stride_h + c, (a * tl.sigmoid(a) * b).to(tl.bfloat16))


@triton.jit
def _act_gate(gu_ptr, x_ptr, wg_ptr, h_ptr, stride_gu, stride_x, stride_h, N: tl.constexpr, K: tl.constexpr):
    r = tl.program_id(0)
    k = tl.arange(0, K)
    g = tl.sum(tl.load(x_ptr + r * stride_x + k).to(tl.float32) * tl.load(wg_ptr + k).to(tl.float32), axis=0)
    s = tl.sigmoid(g)
    c = tl.arange(0, N)
    a = tl.load(gu_ptr + r * stride_gu + c).to(tl.float32)
    b = tl.load(gu_ptr + r * stride_gu + N + c).to(tl.float32)
    tl.store(h_ptr + r * stride_h + c, (s * a * tl.sigmoid(a) * b).to(tl.bfloat16))


@triton.jit
def _gate_mul(x_ptr, wg_ptr, out_ptr, stride_x, stride_o, K: tl.constexpr):
    r = tl.program_id(0)
    k = tl.arange(0, K)
    g = tl.sum(tl.load(x_ptr + r * stride_x + k).to(tl.float32) * tl.load(wg_ptr + k).to(tl.float32), axis=0)
    o = tl.load(out_ptr + r * stride_o + k).to(tl.float32)
    tl.store(out_ptr + r * stride_o + k, (o * tl.sigmoid(g)).to(tl.bfloat16))


def bufs(m):
    return [
        {
            "gu": torch.randn(m, 2 * INTER, device=dev, dtype=torch.bfloat16),
            "h": torch.empty(m, INTER, device=dev, dtype=torch.bfloat16),
            "x": torch.randn(m, D, device=dev, dtype=torch.bfloat16),
            "wg": (torch.randn(1, D, device=dev) * 0.02).to(torch.bfloat16),
            "out": torch.randn(m, D, device=dev, dtype=torch.bfloat16),
            "one": torch.zeros(1, device=dev),
        }
        for _ in range(NL)
    ]


def k_act(b):
    _act[(b["gu"].shape[0],)](b["gu"], b["h"], b["gu"].stride(0), b["h"].stride(0), N=INTER)


GATE = os.environ.get("GATE", "torch")  # "vllm": the op ReplicatedLinear dispatches to on ROCm; "torch": F.linear
if GATE == "vllm":
    import vllm.model_executor.layers.utils  # noqa: F401  registers torch.ops.vllm.rocm_unquantized_gemm


def k_gate(b):
    if GATE == "vllm":
        b["g"] = torch.ops.vllm.rocm_unquantized_gemm(b["x"], b["wg"], None)
    else:
        b["g"] = F.linear(b["x"], b["wg"])


def k_sig(b):
    b["s"] = torch.sigmoid(b["g"])


def k_mul(b):
    b["out"].mul_(b["s"])


def k_gate_mul(b):
    _gate_mul[(b["x"].shape[0],)](b["x"], b["wg"], b["out"], b["x"].stride(0), b["out"].stride(0), K=D)


def k_act_gate(b):
    _act_gate[(b["x"].shape[0],)](b["gu"], b["x"], b["wg"], b["h"], b["gu"].stride(0), b["x"].stride(0), b["h"].stride(0), N=INTER, K=D)


PR = os.environ.get("PR43190_FILE")  # path to vllm#43190's shared_expert_gate.py at head 67de3377 (optional)
if PR:
    import importlib.util

    _spec = importlib.util.spec_from_file_location("pr43190", PR)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)

    def k_pr(b):
        _mod.fused_shared_expert_gate(b["x"], b["wg"], b["out"])


def k_floor(b):
    b["one"].add_(1.0)


VARIANTS = {
    "floor": [k_floor],
    "default": [k_act, k_gate, k_sig, k_mul],
    "default_gate_only": [k_gate, k_sig, k_mul],
    "fused_gate": [k_act, k_gate_mul],
    "fused_gate_only": [k_gate_mul],
    "fold": [k_act_gate],
}
if PR:
    VARIANTS["pr43190"] = [k_act, k_pr]
    VARIANTS["pr43190_only"] = [k_pr]

with open(out_file, "a") as fh:
    for m in [int(v) for v in os.environ.get("MS", "1 4 8").split()]:
        L = bufs(m)
        for b in L:
            k_gate(b)
            k_sig(b)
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
                a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(REPLAYS):
                    g.replay()
                z.record()
                torch.cuda.synchronize()
                t.append(a.elapsed_time(z) * 1000 / (REPLAYS * NL))
            row = {"gate": GATE, "m": m, "variant": name, "kernels_per_layer": len(ks), "us_per_layer": round(statistics.median(t), 3), "us_min": round(min(t), 3), "us_max": round(max(t), 3)}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(row, flush=True)
            del g

# Error check against an fp32 reference of out = sigmoid(x.wg) * (h @ Wd^T), h = silu(a) * b. Relative L2 over 4096 rows.
with open(out_file, "a") as fh:
    rows = 4096
    x = torch.randn(rows, D, device=dev)
    wg = torch.randn(1, D, device=dev) * 0.02
    wd = torch.randn(D, INTER, device=dev) * 0.02
    gu = torch.randn(rows, 2 * INTER, device=dev)
    a, b_ = gu[:, :INTER], gu[:, INTER:]
    ref = torch.sigmoid(x @ wg.T) * ((F.silu(a) * b_) @ wd.T)
    xb, wgb, wdb, gub = x.bfloat16(), wg.bfloat16(), wd.bfloat16(), gu.bfloat16()
    ab, bb = gub[:, :INTER], gub[:, INTER:]
    h = (F.silu(ab.float()) * bb.float()).bfloat16()
    o = h @ wdb.T
    default = torch.sigmoid(F.linear(xb, wgb)) * o
    fused = o.clone()
    _gate_mul[(rows,)](xb, wgb, fused, xb.stride(0), fused.stride(0), K=D)
    hf = torch.empty_like(h)
    _act_gate[(rows,)](gub, xb, wgb, hf, gub.stride(0), xb.stride(0), hf.stride(0), N=INTER, K=D)
    fold = hf @ wdb.T
    for name, v in [("default", default), ("fused_gate", fused), ("fold", fold)]:
        err = ((v.float() - ref).norm() / ref.norm()).item()
        row = {"check": "rel_l2_vs_fp32", "variant": name, "value": float(f"{err:.4g}")}
        fh.write(json.dumps(row) + "\n")
        print(row, flush=True)
