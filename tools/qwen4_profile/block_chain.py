"""Chained-graph timing of one Qwen4 MoE block (experiment E2 of oqh-residual-gap.md).

`scripts/expert_microbench.py` evaluates every call, so each number includes a
host sync that is larger than the kernel differences being sought. Here N calls
of one layer's whole MoE block form one lazy chain (each call's input depends on
the previous output) and a single `mx.eval` at the end pays the sync once.

    OMLX_SRC=<omlx checkout> python -m tools.qwen4_profile.block_chain run \
        --checkpoint <dir> --label NAME --layers 5,8,30,4,20,31 --out chain.jsonl
    python -m tools.qwen4_profile.block_chain report chain.jsonl

`run` needs the GPU to itself. `report` is pure Python. Random activations, no
text; the chain mixes the block output back into a fixed input so values stay
bounded, which is the same extra work in every arm and is also timed alone.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

ARMS = ("fused", "no-shared-fold", "composed", "no-rotation", "swiglu-for-act-split", "chain-only")
OQH_ONLY = ("no-rotation", "swiglu-for-act-split")

# Served numbers the method is checked against (oqh-residual-gap.md, 1K, MTP off).
SERVED_FUSION_GAIN_MS = 0.92  # stock to #5998: the routed-decode fusion, 40 layers
SERVED_FUSION_TOL_MS = 0.30
SERVED_FOLD_GAIN_MS = 0.050  # #5998 to the fold build
SERVED_FOLD_TOL_MS = 0.07
SERVED_RESIDUAL_US_PER_LAYER = (9.1, 11.1)  # 0.365 to 0.445 ms over 40 layers
LAYERS = 40

MAX_BUILD_SHARE = 0.5  # graph build time per call over total per call
MAX_CHAIN_SPREAD = 0.05  # (max - min) / median across chains
DOWN_TERM_US = 1.5  # 5-bit minus 4-bit down: a term at or above, not a term below DOWN_NOT_US
DOWN_NOT_US = 0.5
GAP_IN_BLOCK_US = 5.0  # isolated oQh minus oQe: the gap is in the block at or above
GAP_NOT_IN_BLOCK_US = 3.0
ACCOUNTED_SHARE = 0.8
FIVE_BIT_LAYERS = 29  # layers of oQ4h-hc8 whose down projection is 5-bit


# ---- report (pure) --------------------------------------------------------------------------------


def _med(values):
    return statistics.median(values)


def per_layer(rows):
    """{(label, layer, arm): row} from jsonl rows."""
    return {(r["label"], r["layer"], r["arm"]): r for r in rows}


def corrected(table, label, layer, arm):
    """Per-call us of an arm minus the chain-only arm of the same layer."""
    base = table[(label, layer, "chain-only")]["median_us"]
    return table[(label, layer, arm)]["median_us"] - base


def validity(rows):
    """Per-row validity problems: host-bound builds and unstable chains."""
    problems = []
    for r in rows:
        if r["build_us"] > MAX_BUILD_SHARE * r["median_us"]:
            problems.append(f"{r['label']} L{r['layer']} {r['arm']}: build {r['build_us']:.1f} us of {r['median_us']:.1f} us per call")
        spread = (max(r["chain_us"]) - min(r["chain_us"])) / r["median_us"]
        if spread > MAX_CHAIN_SPREAD:
            problems.append(f"{r['label']} L{r['layer']} {r['arm']}: chain spread {spread:.1%}")
    for r in rows:
        if r["arm"] in ("fused", "no-shared-fold") and not r.get("engaged"):
            problems.append(f"{r['label']} L{r['layer']} {r['arm']}: fused plan not engaged")
        if r["arm"] == "fused" and r.get("expect_fold") and not r.get("shared_folded"):
            problems.append(f"{r['label']} L{r['layer']} fused: shared expert not folded in this build")
    return problems


def terms(rows, label):
    """The measured terms of one model, us per call, medians over its layers."""
    t = per_layer(rows)
    layers = sorted({r["layer"] for r in rows if r["label"] == label})
    have = lambda arm: all((label, l, arm) in t for l in layers)
    out = {"layers": layers}
    c = lambda arm, layer: corrected(t, label, layer, arm)
    if have("fused") and have("chain-only"):
        out["fused"] = _med([c("fused", l) for l in layers])
    if have("no-shared-fold"):
        out["shared_fold"] = _med([c("no-shared-fold", l) - c("fused", l) for l in layers])
    if have("composed"):
        out["fusion"] = _med([c("composed", l) - c("no-shared-fold", l) for l in layers]) if have("no-shared-fold") else None
    if have("no-rotation"):
        out["rotation"] = _med([c("fused", l) - c("no-rotation", l) for l in layers])
    if have("swiglu-for-act-split"):
        out["act_split_had"] = _med([c("fused", l) - c("swiglu-for-act-split", l) for l in layers])
    bits = {l: t[(label, l, "fused")]["down_bits"] for l in layers if (label, l, "fused") in t}
    four = [c("fused", l) for l in layers if bits.get(l) == 4]
    five = [c("fused", l) for l in layers if bits.get(l) == 5]
    if four and five:
        out["down5_minus_down4"] = _med(five) - _med(four)
    return out


def report(rows, oqh_label, affine_label=None):
    """Apply the predeclared reading rule. Returns a dict of numbers and verdicts."""
    res = {"validity_problems": validity(rows), "oqh": terms(rows, oqh_label)}
    o = res["oqh"]
    checks = {}
    if o.get("fusion") is not None:
        ms = o["fusion"] * LAYERS / 1000
        checks["fusion_gain_ms"] = ms
        checks["fusion_matches_served"] = abs(ms - SERVED_FUSION_GAIN_MS) <= SERVED_FUSION_TOL_MS
    if "shared_fold" in o:
        ms = o["shared_fold"] * LAYERS / 1000
        checks["fold_gain_ms"] = ms
        checks["fold_matches_served"] = abs(ms - SERVED_FOLD_GAIN_MS) <= SERVED_FOLD_TOL_MS
    res["method_checks"] = checks
    if "down5_minus_down4" not in o:  # also what a missing down_bits key (global fallback) looks like
        res["validity_problems"].append(f"{oqh_label}: measured layers do not include both 4-bit and 5-bit down")
    method_valid = not res["validity_problems"] and all(
        checks.get(k) is True for k in ("fusion_matches_served", "fold_matches_served")
    )
    res["method_valid"] = method_valid
    d = o.get("down5_minus_down4")
    if d is not None:
        res["down_bits_verdict"] = (
            "a term" if d >= DOWN_TERM_US else "not a term" if d < DOWN_NOT_US else "partial")
    if affine_label:
        a = terms(rows, affine_label)
        common = sorted(set(o["layers"]) & set(a["layers"]))
        t = per_layer(rows)
        gaps = [corrected(t, oqh_label, l, "fused") - corrected(t, affine_label, l, "fused") for l in common]
        if gaps:
            g = _med(gaps)
            res["isolated_gap_us"] = g
            res["gap_verdict"] = (
                "gap is in the block" if g >= GAP_IN_BLOCK_US
                else "gap is not in the block" if g <= GAP_NOT_IN_BLOCK_US else "partial")
            parts = [o.get("rotation"), o.get("act_split_had")]
            five_share = None
            if d is not None:
                five_share = max(d, 0.0) * FIVE_BIT_LAYERS / LAYERS
            accounted = sum(p for p in parts if p is not None and p > 0) + (five_share or 0.0)
            res["accounted_us"] = accounted
            res["accounted_share"] = accounted / g if g > 0 else None
            res["accounted_enough"] = (accounted / g >= ACCOUNTED_SHARE) if g > 0 else None
    return res


# ---- run (needs mlx, an omlx checkout and the GPU) ----------------------------------------------------


def _down_bits(cfg, layer):
    key = f"language_model.model.layers.{layer}.mlp.switch_mlp.down_proj"
    e = (cfg.get("omlx_oqh") or {}).get("tensors", {}).get(key)
    if e is None:
        q = cfg.get("quantization", {})
        e = q.get(key) if isinstance(q.get(key), dict) else q
    return e.get("bits")


@contextlib.contextmanager
def _arm(name, block, routed, x):
    """Enter an arm's state, build its plan outside the timer, restore on exit."""
    import mlx.core as mx
    import mlx.nn as nn

    undo = []
    slot = "_omlx_routed_decode_plan"
    if name == "no-shared-fold":
        orig = routed._shared_formats
        routed._shared_formats = lambda *a, **k: None
        undo.append(lambda: setattr(routed, "_shared_formats", orig))
    elif name == "composed":
        orig = routed._DISABLED
        routed._DISABLED = True
        undo.append(lambda: setattr(routed, "_DISABLED", orig))
    block.__dict__.pop(slot, None)
    plan = routed.routed_decode_plan(block, x) if name != "composed" else None
    oqh = getattr(plan, "oqh", None)
    if name in OQH_ONLY and oqh is None:
        for f in undo:
            f()
        block.__dict__.pop(slot, None)
        yield None
        return
    if name == "no-rotation":
        object.__setattr__(oqh.gate, "rotated_input", lambda v: v)
        undo.append(lambda: oqh.gate.__dict__.pop("rotated_input", None))
    elif name == "swiglu-for-act-split":
        orig = routed.oqh_fast.act_split_had

        def swiglu(y, signs, bl, *a, **k):
            n = y.shape[-1] // 2
            return nn.silu(y[..., :n]) * y[..., n:]

        routed.oqh_fast.act_split_had = swiglu
        undo.append(lambda: setattr(routed.oqh_fast, "act_split_had", orig))
    try:
        mx.eval(block(x))  # first call: plan, kernel build and proof eval stay out of the timer
        yield {"engaged": plan is not None, "plan": plan, "oqh": oqh is not None,
               "shared_folded": getattr(oqh, "shared", None) is not None if oqh is not None else
               bool(getattr(plan, "fold", False))}
    finally:
        for f in reversed(undo):
            f()
        block.__dict__.pop(slot, None)


def _sha(src):
    if not src:
        return None
    import subprocess

    out = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip()[:8] or None


def _chain(step, x0, n):
    import mlx.core as mx

    x = x0
    t0 = time.perf_counter()
    for _ in range(n):
        x = step(x)
    built = time.perf_counter() - t0
    mx.eval(x)
    total = time.perf_counter() - t0
    return total / n * 1e6, built / n * 1e6


def run(a):
    if os.environ.get("OMLX_SRC"):
        sys.path.insert(0, os.environ["OMLX_SRC"])
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import mlx.core as mx

    from omlx.patches import qwen35_moe_routed_decode as routed
    from omlx.patches.qwen35_moe_router import apply_qwen35_moe_router_patch
    from tools.qwen4_profile.cli import load_checkpoint

    if a.tiny:  # plumbing smoke test: random tiny model, numbers mean nothing
        from tools.qwen4_profile import tiny

        lm, tcfg = tiny.build(layers=4, hidden=128)
        path, cfg = Path("tiny-random"), {"text_config": {"hidden_size": tcfg.text_config.hidden_size}}
    else:
        path = Path(a.checkpoint)
        lm, cfg = load_checkpoint(path, "mmap", False)
    apply_qwen35_moe_router_patch()
    routed.apply_qwen35_moe_routed_decode_patch()
    hidden = cfg.get("text_config", cfg)["hidden_size"]
    mx.random.seed(a.seed)
    x0 = (mx.random.normal((1, 1, hidden)) * 0.5).astype(mx.bfloat16)
    mx.eval(x0)
    layers = [int(s) for s in a.layers.split(",")]
    arms = [m for m in ARMS if m in a.arms.split(",")] if a.arms else list(ARMS)
    sha = _sha(os.environ.get("OMLX_SRC"))
    results = {}
    for rep in range(a.repeats + 1):  # repetition 0 is the untimed warm-up
        order = arms[rep % len(arms):] + arms[: rep % len(arms)]  # order rotates, so arms share each stretch
        for layer in layers:
            block = lm.model.layers[layer].mlp
            for arm in order:
                step = (lambda v: x0 + v * 0.01) if arm == "chain-only" else None
                with _arm(arm, block, routed, x0) as state:
                    if state is None and arm != "chain-only":
                        continue
                    if step is None:
                        step = lambda v, b=block: x0 + b(v) * 0.01
                    per, built = _chain(step, x0, a.chain if rep else max(a.chain // 4, 8))
                    if rep == 0:
                        continue
                    r = results.setdefault((layer, arm), {
                        "label": a.label, "model": path.name, "layer": layer, "arm": arm,
                        "down_bits": _down_bits(cfg, layer), "chain_len": a.chain,
                        "oqh": bool(state and state["oqh"]), "engaged": bool(state and state["engaged"]),
                        "expect_fold": a.expect_fold, "omlx_sha": sha, "shared_folded": bool(state and state["shared_folded"]),
                        "chain_us": [], "build_us_each": []})
                    r["chain_us"].append(per)
                    r["build_us_each"].append(built)
    with open(a.out, "a") as out:
        for r in results.values():
            r["median_us"] = _med(r["chain_us"])
            r["build_us"] = _med(r.pop("build_us_each"))
            out.write(json.dumps(r) + "\n")
    print(f"wrote {len(results)} rows, peak {mx.get_peak_memory() / 1e9:.1f} GB")


def main(argv=None):
    p = argparse.ArgumentParser(prog="block_chain")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint")
    r.add_argument("--tiny", action="store_true", help="random tiny model, to check the plumbing only")
    r.add_argument("--label", required=True)
    r.add_argument("--layers", default="5,8,30,4,20,31")
    r.add_argument("--arms", default="")
    r.add_argument("--chain", type=int, default=200)
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--expect-fold", action="store_true", help="the build under test folds the shared expert")
    r.add_argument("--out", required=True)
    s = sub.add_parser("report")
    s.add_argument("jsonl", nargs="+")
    s.add_argument("--oqh-label", default="oq4h-hc8")
    s.add_argument("--affine-label", default="oq4e")
    a = p.parse_args(argv)
    if a.cmd == "run":
        if not a.tiny and not a.checkpoint:
            p.error("run needs --checkpoint or --tiny")
        run(a)
    else:
        rows = [json.loads(l) for f in a.jsonl for l in open(f)]
        print(json.dumps(report(rows, a.oqh_label, a.affine_label), indent=1))


if __name__ == "__main__":
    main()
