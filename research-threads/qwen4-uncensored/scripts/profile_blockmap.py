"""Latency of one Qwen4 MoE block by routed-expert format, through the runtime's own decode patches.

A block is the real mlx-vlm sparse MoE block (router, 256 routed experts, top-8, shared expert), built with random
weights in the format under test (kernel time does not depend on the values) and run through the engine's router and
routed-decode patches. A step is 40 blocks drawn from K distinct layers, so the expert reads come from memory and not
from cache, chained and pipelined the way decode is (build step n+1 while step n runs). The reported block time is
(step with blocks - step with an identity in their place) / 40, per row count. The gate/up and the down format are
varied one at a time from the 4-bit group-64 base.

    python profile_blockmap.py --out rows.jsonl [--formats 4:64,5:64] [--part gateup|down|both]
"""

import argparse
import json
import statistics
import subprocess
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

H, I, E, TOPK, SHARED = 2048, 512, 256, 8, 512
LAYERS = 40


def build_block(gu, down, seed):
    """One block; gu and down are (bits, group)."""
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock

    mx.random.seed(seed)
    cfg = SimpleNamespace(hidden_size=H, moe_intermediate_size=I, shared_expert_intermediate_size=SHARED,
                          num_experts=E, num_experts_per_tok=TOPK, norm_topk_prob=True)
    b = Qwen3_5MoeSparseMoeBlock(cfg)
    b.set_dtype(mx.bfloat16)
    sw = b.switch_mlp
    for name, (bits, g) in (("gate_proj", gu), ("up_proj", gu), ("down_proj", down)):
        setattr(sw, name, getattr(sw, name).to_quantized(group_size=g, bits=bits))
        mx.eval(getattr(sw, name).parameters())
    se = b.shared_expert
    for n in ("gate_proj", "up_proj", "down_proj"):
        setattr(se, n, nn.QuantizedLinear.from_linear(getattr(se, n), 128, 8))
    b.shared_expert_gate = nn.QuantizedLinear.from_linear(b.shared_expert_gate, 64, 8)
    mx.eval(b.parameters())
    b.eval()  # a loaded model is in eval mode; the plan builder refuses training blocks
    return b


class LmHead(nn.Module):
    """The vocabulary projection (N=248320, K=2048); the first 2048 outputs feed the chain."""

    def __init__(self, f):
        super().__init__()
        mx.random.seed(7)
        lin = nn.Linear(H, 248320, bias=False)
        lin.set_dtype(mx.bfloat16)
        self.q = nn.QuantizedLinear.from_linear(lin, f[1], f[0])
        mx.eval(self.q.parameters())

    def __call__(self, x):
        return self.q(x)[..., :H]


class Holder(nn.Module):
    """Stands in for the loaded model: the gate/up fusion keys on the module path of the model's class."""

    __module__ = "mlx_vlm.models.qwen4_exp.bench"

    def __init__(self, blocks):
        super().__init__()
        self.blocks = blocks


def fuse(blocks):
    from omlx.patches.qwen35_moe_gate_up import apply_qwen35_moe_gate_up_fusion

    n = apply_qwen35_moe_gate_up_fusion(Holder(blocks))
    assert n == len(blocks), n
    mx.eval([b.parameters() for b in blocks])


def pipelined(step, x, reps):
    """ms per step and host ms per step of `reps` dependent steps, each submitted without waiting."""
    y = step(x)
    mx.eval(y)
    host = 0.0
    t0 = time.perf_counter()
    for _ in range(reps):
        h0 = time.perf_counter()
        y = step(y)
        mx.async_eval(y)
        host += time.perf_counter() - h0
    mx.eval(y)
    return (time.perf_counter() - t0) / reps * 1e3, host / reps * 1e3


def build_ms(step, x, n=20):
    """Host time to build one step's graph, without evaluating it."""
    t0 = time.perf_counter()
    outs = [step(x) for _ in range(n)]
    t = (time.perf_counter() - t0) / n * 1e3
    mx.eval(outs)
    return t


def measure(blocks, rows, trials, reps, compile_steps):
    x = (mx.random.normal((1, rows, H)) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    k = len(blocks)

    def with_blocks(v):
        for i in range(LAYERS):
            v = v + blocks[i % k](v) * 0.01
        return v

    def ident(v):
        for _ in range(LAYERS):
            v = v + v * 0.01
        return v

    # Compiled, so the host replays a recorded graph and does not rebuild it in Python every step; the plans are
    # built by one eager call first (their builder evaluates arrays, which tracing cannot do).
    mx.eval(with_blocks(x))
    if compile_steps:
        with_blocks, ident = mx.compile(with_blocks), mx.compile(ident)
    res = {"block": [], "ident": [], "host_block": [], "build": build_ms(with_blocks, x)}
    for t in range(trials + 1):
        a = pipelined(with_blocks, x, reps)
        z = pipelined(ident, x, reps)
        if t:  # trial 0 compiles kernels
            res["block"].append(a[0]); res["host_block"].append(a[1]); res["ident"].append(z[0])
    return res


def engaged(block, rows):
    from omlx.patches import qwen35_moe_routed_decode as routed

    x = mx.zeros((1, rows, H), dtype=mx.bfloat16)
    if rows == 1:
        return routed.routed_decode_plan(block, x) is not None
    return routed.routed_verify_window(block, x) is not None


def agrees(block, rows):
    """Fused output against the composed block on one random input (a check that the fused path computes the block)."""
    x = (mx.random.normal((1, rows, H)) * 0.5).astype(mx.bfloat16)
    cls = type(block)
    fused = cls.__call__(block, x)
    comp = cls.__call__._omlx_routed_decode_original(block, x)
    d = mx.abs(fused.astype(mx.float32) - comp.astype(mx.float32)).max() / (mx.abs(comp.astype(mx.float32)).max() + 1e-9)
    return float(d)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--formats", default="4:64", help="comma list bits:group")
    p.add_argument("--part", default="gateup", choices=["gateup", "down", "both", "lmhead"])
    p.add_argument("--base", default="4:64")
    p.add_argument("--distinct", type=int, default=6, help="distinct layers cycled to fill 40")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--reps", type=int, default=12)
    p.add_argument("--eager", action="store_true", help="do not mx.compile the step")
    p.add_argument("--rows", default="1,2,3,4", help="1 = decode; 2..4 = verify window of MTP depth 1..3")
    a = p.parse_args()

    from omlx.patches.qwen35_gdn_prework import apply_qwen35_gdn_prework_patch  # noqa: F401  (import check only)
    from omlx.patches.qwen35_moe_router import apply_qwen35_moe_router_patch
    from omlx.patches import qwen35_moe_routed_decode as routed

    assert apply_qwen35_moe_router_patch() and routed.apply_qwen35_moe_routed_decode_patch()
    import omlx

    sha = subprocess.run(["git", "-C", str(__import__("pathlib").Path(omlx.__file__).parents[1]), "rev-parse", "--short=8", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or getattr(omlx, "__version__", "unknown")
    bad = []
    pf = lambda s: tuple(int(v) for v in s.split(":"))
    base = pf(a.base)
    for spec in a.formats.split(","):
        f = pf(spec)
        if a.part == "lmhead":
            blocks = [LmHead(f)]
        else:
            gu, dn = {"gateup": (f, base), "down": (base, f), "both": (f, f)}[a.part]
            blocks = [build_block(gu, dn, 100 + i) for i in range(a.distinct)]
            fuse(blocks)
        for rows in (int(r) for r in a.rows.split(",")):
            eng = [True] if a.part == "lmhead" else [engaged(b, rows) for b in blocks[:2]]
            err = agrees(blocks[0], rows) if all(eng) and a.part != "lmhead" else None
            r = measure(blocks, rows, a.trials, a.reps, not a.eager)
            mb, mi = statistics.median(r["block"]), statistics.median(r["ident"])
            row = {"omlx": sha, "part": a.part, "bits": f[0], "group": f[1], "base": a.base, "rows": rows,
                   "distinct_layers": a.distinct, "compiled": not a.eager, "engaged": all(eng), "fused_vs_composed_max_rel_diff": err,
                   "step_ms": mb, "ident_ms": mi, "block_us": (mb - mi) / LAYERS * 1e3,
                   "host_over_step": statistics.median(r["host_block"]) / mb,
                   "build_ms": r["build"], "gpu_bound": r["build"] < 0.5 * mb,
                   "spread": (max(r["block"]) - min(r["block"])) / mb}
            bad.append(row) if not row["engaged"] else None
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        del blocks
        mx.clear_cache()
    if bad:
        raise SystemExit(f"{len(bad)} rows did not engage the fused path")


if __name__ == "__main__":
    main()
