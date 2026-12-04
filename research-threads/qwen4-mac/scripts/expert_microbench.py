"""Time one layer's routed experts at the decode shape (1 token, top-8), alone.

The module profiler syncs at every wrapped call, which multiplies a real-model decode step about 5x, so its shares
cannot say whether one expert kernel is slower than another. This times only `mlp.switch_mlp` of the chosen layers:
one token of random activations, a fresh random set of 8 distinct experts per call (pre-drawn, same seed for every
checkpoint), `mx.eval` on the output inside the timer. Prints one JSON line per layer.

    OMLX_SRC=<omlx checkout> <python with mlx> research-threads/qwen4-mac/scripts/expert_microbench.py \
        --checkpoint <dir> --label NAME --layers 0,1,2 --out file.jsonl
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--label", required=True)
p.add_argument("--layers", default="0,1,2")
p.add_argument("--iters", type=int, default=400)
p.add_argument("--warmup", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
if os.environ.get("OMLX_SRC"):
    sys.path.insert(0, os.environ["OMLX_SRC"])
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import mlx.core as mx  # noqa: E402
from tools.qwen4_profile.cli import load_checkpoint  # noqa: E402

path = Path(a.checkpoint)
lm, cfg = load_checkpoint(path, "mmap", False)
text = cfg.get("text_config", cfg)
hidden, n_exp, top_k = text["hidden_size"], text["num_experts"], text["num_experts_per_tok"]
oqh = (cfg.get("omlx_oqh") or {}).get("tensors", {})
quant = cfg.get("quantization", {})

mx.random.seed(a.seed)
x = (mx.random.normal((1, 1, hidden)) * 0.5).astype(mx.bfloat16)
choices = [mx.random.permutation(n_exp)[:top_k].reshape(1, 1, top_k).astype(mx.uint32)
           for _ in range(a.warmup + a.iters)]
mx.eval(x, *choices)

with open(a.out, "a") as out:
    for layer in (int(s) for s in a.layers.split(",")):
        mod = lm.model.layers[layer].mlp.switch_mlp
        fmt = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            k = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}"
            e = oqh.get(k) or (quant.get(k) if isinstance(quant.get(k), dict) else None) or quant
            fmt[proj] = {"oqh": k in oqh, "bits": e.get("bits"), "group_size": e.get("group_size")}
        times = []
        for i, inds in enumerate(choices):
            mx.eval(x)
            t0 = time.perf_counter()
            mx.eval(mod(x, inds))
            dt = time.perf_counter() - t0
            if i >= a.warmup:
                times.append(dt * 1e6)
        times.sort()
        row = {"label": a.label, "model": path.name, "layer": layer, "module": type(mod).__name__, "format": fmt,
               "iters": a.iters, "median_us": statistics.median(times), "p10_us": times[len(times) // 10],
               "p90_us": times[9 * len(times) // 10]}
        out.write(json.dumps(row) + "\n")
        print(json.dumps(row))
