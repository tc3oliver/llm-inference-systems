# DWQ for Qwen4-35B-A3B oQ4e: train expert scales/biases (layers 2-39) against cached BF16 top-k targets.
# Load path and settings follow dwq_probe.py. Run from the repository root with OMLX_SRC set, through the
# GPU lock. Resumes from <out-dir>/ckpt.safetensors; writes the servable checkpoint when all steps are done.
#   gpu-job.sh python research-threads/qwen4-compression/scripts/dwq_train.py --model <oQ4e dir> \
#       --cache <training cache> --out-dir <run dir> --save-model <new dir>
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.environ["OMLX_SRC"])  # the research oMLX build
sys.path.insert(0, os.getcwd())  # repository root, for tools.quant_kl
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import dwq_io
from tools.quant_kl import kl

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--cache", required=True)
ap.add_argument("--out-dir", required=True); ap.add_argument("--save-model", default="")
ap.add_argument("--steps", type=int, default=900); ap.add_argument("--stop-after", type=int, default=0,
                help="stop after this many steps in this process (a test run); no model is written")
ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--ckpt-every", type=int, default=100)
ap.add_argument("--layers", default="2-39"); ap.add_argument("--limit-gib", type=float, default=51)
a = ap.parse_args()
mx.set_memory_limit(int(a.limit_gib * 2**30))
md, out = Path(a.model), Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
config = json.load(open(md / "config.json"))
from omlx.utils.model_loading import maybe_apply_pre_load_patches
maybe_apply_pre_load_patches(str(md), for_vlm=True)
from omlx.oqh import loading as ol
ol.require_native(config); ol.install_load_hook()
from mlx_vlm.utils import load_model
from tools.quant_kl import cli
_, layer_cls = cli._oq()._streamed_text_args(md, config)
sys.modules[layer_cls.__module__].configure_ple_runtime(md, mode="mmap")
_lmod = __import__("mlx_vlm.models.qwen4_exp.language", fromlist=["x"])
# fused Metal kernels have no vjp: switch them off so the plain-MLX paths run
_lmod.hc_fused._DISABLED = True
for _n in ("ready", "prep_ready"): setattr(_lmod.attn_fused, _n, lambda *x, **k: False)
lm = load_model(md, lazy=True, strict=False).language_model
ref = np.load(Path(a.cache) / "reference.npz")
tokens, rid, rlp = ref["tokens"], ref["ref_ids"], ref["ref_logp"]
tail_p = kl.tail_logmass(rlp).astype(np.float32)  # teacher tail log-mass, float64 inside, as in the scorer
lo_l, hi_l = map(int, a.layers.split("-"))
assert lo_l >= 2, "layers 0 and 1 are killed by backprop through layer 2's PLE block (dwq-feasibility.md)"
lm.freeze(); n = 0
for _nm, m in tree_flatten(lm.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module)):
    if not any(f"layers.{i}." in _nm for i in range(lo_l, hi_l + 1)): continue
    if getattr(m, "mode", None) == "affine" and hasattr(m, "scales") and type(m).__name__ == "QuantizedSwitchLinear":
        m.unfreeze(keys=["scales", "biases"], recurse=False); n += 1
tp = dict(tree_flatten(lm.trainable_parameters()))  # flat {"model.layers.2.mlp....scales": array}
print(f"modules unfrozen {n}, trainable elems {sum(v.size for v in tp.values())/1e9:.3f}B", flush=True)
assert n == 3 * (hi_l - lo_l + 1) and len(tp) == 2 * n
from mlx_lm.tuner.trainer import grad_checkpoint
grad_checkpoint(lm.model.layers[0])
lm.train()
params = {k: v.astype(mx.float32) for k, v in tp.items()}
opt = optim.Adam(learning_rate=a.lr, bias_correction=True)
opt.init(params)

ck = out / "ckpt.safetensors"; step0 = 0
if ck.exists():
    d, meta = mx.load(str(ck), return_metadata=True)
    params = {k: d["p/" + k] for k in params}
    for k in params: opt.state[k]["m"], opt.state[k]["v"] = d["m/" + k], d["v/" + k]
    opt.state["step"] = d["step"]
    step0 = int(meta["step"]); mx.eval(params, opt.state)
    del d; mx.clear_cache()  # the loaded dict would otherwise pin the first step's old arrays (+9 GiB seen on a resume)
    print(f"resumed at step {step0}", flush=True)

def save_ckpt(step):
    d = {"step": opt.state["step"]}
    for k in params: d["p/" + k], d["m/" + k], d["v/" + k] = params[k], opt.state[k]["m"], opt.state[k]["v"]
    tmp = out / "ckpt.tmp.safetensors"
    mx.save_safetensors(str(tmp), d, metadata={"step": str(step)}); os.replace(tmp, ck)

def loss_fn(p, ids, tid, tlp, ltp):
    lm.update(tree_unflatten([(k, v.astype(mx.bfloat16)) for k, v in p.items()]))
    lg = lm(ids).logits[:, :-1].astype(mx.float32)
    s = mx.take_along_axis(lg, tid, axis=-1) - mx.logsumexp(lg, axis=-1, keepdims=True)
    # top-64 KL plus the tail bucket, the quantity tools/quant_kl scores (kl.topk_kl)
    ltq = mx.log(mx.maximum(-mx.expm1(mx.logsumexp(s, axis=-1)), kl.TAIL_FLOOR))
    loss = (mx.exp(tlp) * (tlp - s)).sum(-1) + mx.exp(ltp) * (ltp - ltq)
    return loss.mean(), s
vg = mx.value_and_grad(loss_fn)

seq = dwq_io.order(len(tokens)); log = open(out / "train-log.jsonl", "a")
stop = a.steps if not a.stop_after else min(a.steps, step0 + a.stop_after)
mx.reset_peak_memory()
for it in range(step0, stop):
    j = int(seq[it % len(seq)]); lr = dwq_io.lr_at(it, a.steps, a.lr); opt.learning_rate = lr
    ids, tid, tlp = mx.array(tokens[j:j+1]), mx.array(rid[j:j+1]), mx.array(rlp[j:j+1])
    t = time.time()
    (loss, s), g = vg(params, ids, tid, tlp, mx.array(tail_p[j:j+1]))
    mx.eval(loss, s, g); t1 = time.time() - t
    if it == 0:  # the in-graph loss must equal the scorer's numpy KL on the same logits
        ref_kl = float(kl.topk_kl(rlp[j], np.array(s[0])).mean())
        print(f"selfcheck loss {float(loss):.6f} numpy {ref_kl:.6f}", flush=True)
        assert abs(float(loss) - ref_kl) <= 1e-3 * max(ref_kl, 1e-3), "loss differs from kl.topk_kl"
    assert np.isfinite(float(loss)), f"non-finite loss at step {it}"
    params = opt.apply_gradients(g, params); mx.eval(params, opt.state)
    row = {"step": it, "seq": j, "category": str(ref["cats"][j]), "loss": float(loss), "lr": lr, "tokens": int(ids.shape[1]),
           "fwd_bwd_s": round(t1, 2), "step_s": round(time.time() - t, 2),
           "peak_gib": round(mx.get_peak_memory() / 2**30, 2), "active_gib": round(mx.get_active_memory() / 2**30, 2)}
    log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row), flush=True)
    if (it + 1) % a.ckpt_every == 0 and it + 1 < stop: save_ckpt(it + 1)
if stop < a.steps:
    save_ckpt(stop); print(f"stopped at step {stop} (test run); no model written", flush=True); sys.exit(0)
save_ckpt(a.steps)
if a.save_model:
    mx.eval(params)
    upd = {dwq_io.PREFIX + k: np.array(v) for k, v in params.items()}
    print(f"writing {len(upd)} tensors to the new checkpoint", flush=True)
    dwq_io.write_checkpoint(md, a.save_model, upd)
    for k, v in upd.items():  # read back: the stored value is the bf16 rounding of the trained fp32 value
        back = dwq_io.read_tensor(a.save_model, k)
        want = dwq_io.from_bytes(dwq_io.to_bytes(v, "BF16"), "BF16", v.shape)
        assert np.array_equal(back, want), k
    print("checkpoint written and read back", flush=True)
