# One-hour DWQ feasibility: train quant scales/biases of Qwen4 against cached BF16 top-k targets.
import argparse, json, sys, time
from pathlib import Path
import os
sys.path.insert(0, os.environ["OMLX_SRC"])  # the research oMLX build
sys.path.insert(0, os.getcwd())  # run from the repository root, for tools.quant_kl
import numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--scope", default="experts")
ap.add_argument("--batch", type=int, default=1); ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--layer", type=int, default=-1)
ap.add_argument("--layers", default="", help="inclusive range a-b; overrides --layer")
ap.add_argument("--dry", type=int, default=0)
ap.add_argument("--ckpt", type=int, default=1); ap.add_argument("--limit-gib", type=float, default=51)
ap.add_argument("--cache", default=str(Path.home()/".cache/quant-kl/qwen4-35b-a3b-bf16-r849378c"))
a = ap.parse_args()
if a.dry: mx.set_default_device(mx.cpu)
mx.set_memory_limit(int(a.limit_gib * 2**30))
md = Path(a.model); config = json.load(open(md/"config.json"))
from omlx.utils.model_loading import maybe_apply_pre_load_patches
maybe_apply_pre_load_patches(str(md), for_vlm=True)
from omlx.oqh import loading as ol
ol.require_native(config); ol.install_load_hook()
from mlx_vlm.utils import load_model
from tools.quant_kl import cli
import sys as _s
_, layer_cls = cli._oq()._streamed_text_args(md, config)
_s.modules[layer_cls.__module__].configure_ple_runtime(md, mode="mmap")
_lmod = __import__('mlx_vlm.models.qwen4_exp.language', fromlist=['x'])
# fused Metal kernels have no vjp: switch them off so the plain-MLX paths run
_lmod.hc_fused._DISABLED = True
for _n in ("ready", "prep_ready"): setattr(_lmod.attn_fused, _n, lambda *x, **k: False)
print("patched", _lmod.__file__.split("omlx/")[-1], flush=True)
lm = load_model(md, lazy=True, strict=False).language_model
ref = np.load(Path(a.cache)/"reference.npz")
tokens, rid, rlp = ref["tokens"], ref["ref_ids"], ref["ref_logp"]
if a.dry: print('dry run reached model load OK; modules', type(lm).__name__); sys.exit(0)
lm.freeze()
n = 0
for _nm, m in tree_flatten(lm.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module)):
    _ly = range(*(lambda x: (x[0], x[1] + 1))(list(map(int, a.layers.split("-"))))) if a.layers else ([a.layer] if a.layer >= 0 else None)
    if _ly is not None and not any(f"layers.{i}." in _nm for i in _ly): continue
    if getattr(m, "mode", None) == "affine" and hasattr(m, "scales"):
        isexp = type(m).__name__ == "QuantizedSwitchLinear"
        if (a.scope == "experts" and isexp) or (a.scope == "all" and m.bits < 8) or a.scope == "everything":
            m.unfreeze(keys=["scales", "biases"], recurse=False); n += 1
tp = lm.trainable_parameters()
nparam = sum(v.size for _, v in tree_flatten(tp))
print(f"modules unfrozen {n}, trainable scale/bias elems {nparam/1e9:.3f}B", flush=True)
if a.ckpt:
    from mlx_lm.tuner.trainer import grad_checkpoint
    grad_checkpoint(lm.model.layers[0])
lm.train()
params = tree_map(lambda x: x.astype(mx.float32), tp)
opt = optim.Adam(learning_rate=1e-6, bias_correction=True)
def loss_fn(p, ids, tid, tlp):
    lm.update(tree_map(lambda x: x.astype(mx.bfloat16), p))
    lg = lm(ids).logits[:, :-1].astype(mx.float32)
    slp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    s = mx.take_along_axis(slp, tid, axis=-1)
    return (mx.exp(tlp) * (tlp - s)).sum(-1).mean()
vg = mx.value_and_grad(loss_fn)
mx.reset_peak_memory()
for it in range(a.steps):
    sl = slice(it * a.batch, (it + 1) * a.batch)
    ids = mx.array(tokens[sl]); tid = mx.array(rid[sl]); tlp = mx.array(rlp[sl])
    t = time.time()
    loss, g = vg(params, ids, tid, tlp)
    mx.eval(loss, g); t1 = time.time() - t
    params = opt.apply_gradients(g, params); mx.eval(params, opt.state)
    dt = time.time() - t
    print(f"step {it} loss {float(loss):.5f} fwd+bwd {t1:.1f}s step {dt:.1f}s tokens {a.batch*ids.shape[1]} peak {mx.get_peak_memory()/2**30:.2f}GiB active {mx.get_active_memory()/2**30:.2f}GiB", flush=True)
