"""Subtractive timing of the real decode step, one process per arm.

Loads a Qwen4 checkpoint through oMLX's own path, applies the decode patches the engine applies, prefills a prompt
and times pipelined greedy decode (the mlx-lm loop: build step n+1 while step n runs). The step is the whole model,
so every term is a difference of two whole-step times and block times add up to the step by construction.

Variants replace the MoE block of chosen layers by a stub that runs only part of it (output is garbage; only the
time is read). Rounds rotate the variant order so every variant shares each stretch of machine time.

    PYTHONPATH=<omlx src>:<repo root> python profile_step.py --checkpoint DIR --label L --out rows.jsonl
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


class Stub(nn.Module):
    """Part of the real block, so the time of the rest can be read as a difference."""

    def __init__(self, block, kind, softmax_topk_row):
        super().__init__()
        object.__setattr__(self, "_b", block)
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_topk", softmax_topk_row)

    def __call__(self, x):
        b, kind = self._b, self._kind
        if kind == "ident":
            return x
        y = x
        if "router" in kind:
            _, scores = self._topk(b["gate"](x), b.top_k)
            y = y + scores.sum().astype(x.dtype) * 0
        if "shared" in kind:
            y = y + mx.sigmoid(b["shared_expert_gate"](x)) * b["shared_expert"](x)
        return y


def load(ckpt):
    from tools.qwen4_profile.cli import load_checkpoint

    lm, cfg = load_checkpoint(Path(ckpt), "resident", False)
    from omlx.patches import qwen35_moe_routed_decode as routed
    from omlx.patches.qwen35_gdn_prework import apply_qwen35_gdn_prework_patch
    from omlx.patches.qwen35_moe_router import apply_qwen35_moe_router_patch

    from omlx.patches.qwen35_moe_gate_up import apply_qwen35_moe_gate_up_fusion

    # The engine fuses gate and up after load; the routed-decode plan needs gate_up_proj.
    assert apply_qwen35_moe_gate_up_fusion(lm) > 0
    apply_qwen35_gdn_prework_patch()
    apply_qwen35_moe_router_patch()
    routed.apply_qwen35_moe_routed_decode_patch()
    return lm, cfg, routed


def requant(lm, spec):
    """In-memory requantization (values are the dequantized ones; only the format changes): head<bits>, gu<bits>,
    down<bits>, joined by '+'. Group size stays 64 for the head and for gate/up, down keeps its own."""
    for part in (spec.split("+") if spec else []):
        kind, bits = part.rstrip("0123456789"), int(part.lstrip("abcdefghijklmnopqrstuvwxyz"))
        if kind == "head":
            h = lm.lm_head
            w = mx.dequantize(h.weight, h.scales, h.biases, group_size=h.group_size, bits=h.bits)
            h.weight, h.scales, h.biases = mx.quantize(w, group_size=64, bits=bits)
            h.bits, h.group_size = bits, 64
            mx.eval(h.parameters())
            continue
        for layer in lm.model.layers:
            m = layer.mlp.switch_mlp
            t = m.gate_up_proj if kind == "gu" else m.down_proj
            w = mx.dequantize(t.weight, t.scales, t.biases, group_size=t.group_size, bits=t.bits)
            t.weight, t.scales, t.biases = mx.quantize(w, group_size=t.group_size, bits=bits)
            t.bits = bits
            mx.eval(t.parameters())
            if kind == "gu":  # the separate views other callers read
                m.gate_proj.weight, m.up_proj.weight = mx.split(t.weight, 2, axis=1)
                m.gate_proj.scales, m.up_proj.scales = mx.split(t.scales, 2, axis=1)
                m.gate_proj.biases, m.up_proj.biases = mx.split(t.biases, 2, axis=1)
                m.gate_proj.bits = m.up_proj.bits = bits
            mx.clear_cache()


def decode_window(lm, cache, tok, steps):
    """Pipelined greedy decode. Returns (wall ms per step, host ms per step to build and submit)."""
    def step(t):
        return mx.argmax(lm(t, cache=cache).logits[:, -1], axis=-1)[:, None]

    nxt = step(tok)
    mx.async_eval(nxt)
    host = 0.0
    t0 = time.perf_counter()
    for _ in range(steps):
        h0 = time.perf_counter()
        n2 = step(nxt)
        mx.async_eval(n2)
        host += time.perf_counter() - h0
        mx.eval(nxt)
        nxt = n2
    mx.eval(nxt)
    wall = time.perf_counter() - t0
    return wall / steps * 1e3, host / steps * 1e3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--label", required=True, help="arm name written to every row")
    p.add_argument("--requant", default="", help="e.g. head8, gu5+down5; recorded in every row")
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--warm", type=int, default=8)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--variants", default="full,ident,router,shared,router+shared,only5,only4")
    p.add_argument("--trace", default="", help="xctrace output dir; also records one traced full window per round")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    lm, cfg, routed = load(a.checkpoint)
    from omlx.patches.qwen35_moe_router import softmax_topk_row

    requant(lm, a.requant)
    layers = lm.model.layers
    n = len(layers)
    five = [i for i in range(n) if _down_bits(layers[i]) == 5]
    four = [i for i in range(n) if i not in five]
    original = [l.mlp for l in layers]

    def install(variant):
        which = {"full": set(), "ident": set(range(n)), "only5": set(four), "only4": set(five)}.get(variant)
        kind = "ident"
        if which is None:
            which, kind = set(range(n)), variant
        for i, l in enumerate(layers):
            l.mlp = Stub(original[i], kind, softmax_topk_row) if i in which else original[i]

    vocab = cfg.get("text_config", cfg)["vocab_size"]
    rng = __import__("numpy").random.default_rng(0)
    prompt = mx.array(rng.integers(4, vocab - 4, size=(1, a.ctx)), dtype=mx.int32)

    def fresh():
        install("full")
        cache = lm.make_cache()
        out = lm(prompt, cache=cache)
        tok = mx.argmax(out.logits[:, -1], axis=-1)[:, None]
        mx.eval(tok)
        return cache, tok

    variants = a.variants.split(",")
    # warm-up pass: compile every kernel specialization of every variant once
    for v in variants:
        cache, tok = fresh()
        install(v)
        decode_window(lm, cache, tok, 4)

    plan_ok = _engaged(lm, routed, cfg.get("text_config", cfg)["hidden_size"])
    if plan_ok is not True:
        raise SystemExit(f"fused routed-decode plan not engaged: {plan_ok}")
    rows = []
    for rnd in range(a.rounds):
        order = variants[rnd % len(variants):] + variants[: rnd % len(variants)]
        for v in order:
            cache, tok = fresh()
            install(v)
            decode_window(lm, cache, tok, a.warm)
            ms, host = decode_window(lm, cache, tok, a.steps)
            r = {"label": a.label, "variant": v, "round": rnd, "ctx": a.ctx, "steps": a.steps,
                 "step_ms": ms, "host_ms": host, "plan_engaged": plan_ok, "requant": a.requant}
            rows.append(r)
            print(json.dumps(r), flush=True)
        if a.trace:
            cache, tok = fresh()
            install("full")
            decode_window(lm, cache, tok, a.warm)
            out = Path(a.trace) / f"{a.label}-r{rnd}.trace"
            tp = subprocess.Popen(
                ["xctrace", "record", "--template", "Metal System Trace", "--output", str(out), "--attach",
                 str(__import__("os").getpid()), "--time-limit", "6s", "--no-prompt"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            time.sleep(3.0)
            t0 = time.time()
            ms, host = decode_window(lm, cache, tok, 40)
            r = {"label": a.label, "variant": "traced-full", "round": rnd, "ctx": a.ctx, "steps": 40,
                 "step_ms": ms, "host_ms": host, "t_start": t0, "trace": out.name}
            tp.communicate(timeout=120)
            rows.append(r)
            print(json.dumps(r), flush=True)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    meds = {v: statistics.median(r["step_ms"] for r in rows if r["variant"] == v) for v in variants}
    print(json.dumps({"label": a.label, "median_step_ms": meds}))


def _down_bits(layer):
    d = layer.mlp.switch_mlp.down_proj
    return getattr(d, "bits", None)


def _engaged(lm, routed, hidden):
    """True if the fused routed-decode plan exists for layer 5's block on a one-token input."""
    b = lm.model.layers[5].mlp
    x = mx.zeros((1, 1, hidden), dtype=mx.bfloat16)
    try:
        return routed.routed_decode_plan(b, x) is not None
    except Exception as e:  # report, do not hide
        return f"error: {e!r}"


if __name__ == "__main__":
    sys.exit(main())
