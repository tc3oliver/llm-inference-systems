# dwq-diagnosis.md stage c2/c3: straight-through HC wrapper check, then a small DWQ sweep on layers 30-39.
# Run from the repository root with OMLX_SRC set, through the GPU lock. One process: load once, check the wrapper
# against the served forward (abort before the sweep if KL >= --max-ste-kl), score the control on a held-out subset,
# then train and score each setting in turn.
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.environ["OMLX_SRC"]); sys.path.insert(0, os.getcwd()); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import dwq_io
from tools.quant_kl import cli, kl

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--train-cache", required=True)
ap.add_argument("--heldout-cache", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--blocks", default="32-39,22-31,12-21,2-11"); ap.add_argument("--seqs-per-block", type=int, default=100)
ap.add_argument("--steps", type=int, default=0, help="optimizer steps per block (default: seqs-per-block / accum)")
ap.add_argument("--accum", type=int, default=2); ap.add_argument("--warmup", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-6); ap.add_argument("--sr", action="store_true")
ap.add_argument("--poc", action="store_true", help="stop after the step-5 checks of the first block; no scoring")
ap.add_argument("--max-seq-s", type=float, default=8); ap.add_argument("--max-peak-gib", type=float, default=36)
ap.add_argument("--max-ste-kl", type=float, default=1e-4); ap.add_argument("--limit-gib", type=float, default=51)
ap.add_argument("--ckpt-dir", default=""); ap.add_argument("--min-gain", type=float, default=0.03)
ap.add_argument("--ref-oqh", type=float, default=0.0282, help="oQ4h-hc8 held-out mean KL for the candidate gate")
a = ap.parse_args(); T0 = time.time()
mx.set_memory_limit(int(a.limit_gib * 2**30))
md = Path(a.model); config = json.load(open(md / "config.json"))
from omlx.utils.model_loading import maybe_apply_pre_load_patches
maybe_apply_pre_load_patches(str(md), for_vlm=True)
from omlx.oqh import loading as ol
ol.require_native(config); ol.install_load_hook()
from mlx_vlm.utils import load_model
_, layer_cls = cli._oq()._streamed_text_args(md, config)
sys.modules[layer_cls.__module__].configure_ple_runtime(md, mode="mmap")
_lm = __import__("mlx_vlm.models.qwen4_exp.language", fromlist=["x"])
lm = load_model(md, lazy=True, strict=False).language_model
out = open(a.out, "a")
def emit(row):
    out.write(json.dumps(row) + "\n"); out.flush(); print(json.dumps(row), flush=True)

# --- the two forward paths -------------------------------------------------------------------------------------
_ready, _prep = _lm.attn_fused.ready, _lm.attn_fused.prep_ready
def attn_fused(on):  # fused attention has no vjp; with no cache it is bit-identical to the plain path (dwq-diagnosis a2/c1)
    _lm.attn_fused.ready, _lm.attn_fused.prep_ready = (_ready, _prep) if on else ((lambda *x, **k: False),) * 2
STE = {"on": False}
_orig_hc = _lm.Qwen4ExpGatedResidual.__call__
def _hc(self, *args, **kw):
    if not STE["on"]:
        return _orig_hc(self, *args, **kw)
    _lm.hc_fused._DISABLED = True; plain = _orig_hc(self, *args, **kw)       # differentiable path
    _lm.hc_fused._DISABLED = False; fused = _orig_hc(self, *args, **kw)      # served value, no vjp needed
    comb = lambda p, f: (p.astype(mx.float32) + mx.stop_gradient(f.astype(mx.float32) - p.astype(mx.float32))).astype(p.dtype)
    return comb(plain, fused) if isinstance(plain, mx.array) else type(plain)(comb(p, f) for p, f in zip(plain, fused))
_lm.Qwen4ExpGatedResidual.__call__ = _hc
def served():  attn_fused(True);  STE["on"] = False; _lm.hc_fused._DISABLED = False
def ste():     attn_fused(False); STE["on"] = True
def plain():   attn_fused(False); STE["on"] = False; _lm.hc_fused._DISABLED = True

held = np.load(Path(a.heldout_cache) / "reference.npz")
train = np.load(Path(a.train_cache) / "reference.npz")
def logp(ids):
    lg = lm(mx.array(ids[None])).logits[:, :-1].astype(mx.float32); lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True); mx.eval(lp); return lp
def subset_kl(idx):  # per-sequence top-64 plus tail KL on the served path
    served(); v = []
    for i in idx:
        lp = logp(held["tokens"][i]); s = mx.take_along_axis(lp, mx.array(held["ref_ids"][i:i + 1]), axis=-1)
        v.append(float(kl.topk_kl(held["ref_logp"][i], np.array(s[0])).mean())); mx.clear_cache()
    return np.array(v)
def summarize_kl(idx, v):  # mean and per-category mean
    cats = [str(held["cats"][i]) for i in idx]
    return {"mean_kl": float(v.mean()), "by_category": {c: float(v[[k for k, x in enumerate(cats) if x == c]].mean()) for c in sorted(set(cats))}}
SUBSETS = {"A": [i for b in (0, 16, 32, 48) for i in range(b, b + 4)], "B": [i for b in (4, 20, 36, 52) for i in range(b, b + 4)]}

# --- c2: does the wrapper reproduce the served forward? ------------------------------------------------------------
par = []
for i in (0, 16, 32, 48):
    served(); lf = logp(held["tokens"][i]); ste(); ls = logp(held["tokens"][i])
    par.append(float((mx.exp(lf) * (lf - ls)).sum(-1).mean())); mx.clear_cache()
emit({"kind": "ste_parity", "seqs": [0, 16, 32, 48], "kl_fused_to_ste": par, "mean": float(np.mean(par)),
      "limit": a.max_ste_kl, "module_training_flag": bool(lm.training)})
if np.mean(par) >= a.max_ste_kl:
    emit({"kind": "abort", "reason": "straight-through forward differs from the served forward"}); sys.exit(3)

# --- all 114 modules are unfrozen so their originals can be read; a block trains by being the only keys in `p` ----------------
lm.freeze(); n = 0
for nm, m in tree_flatten(lm.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module)):
    if any(f"layers.{i}." in nm for i in range(2, 40)) and type(m).__name__ == "QuantizedSwitchLinear" and getattr(m, "mode", None) == "affine":
        m.unfreeze(keys=["scales", "biases"], recurse=False); n += 1
orig = dict(tree_flatten(lm.trainable_parameters())); assert n == 114 and len(orig) == 228
from mlx_lm.tuner.trainer import grad_checkpoint
grad_checkpoint(lm.model.layers[0]); lm.train()
tail_p = kl.tail_logmass(train["ref_logp"]).astype(np.float32)
seq = dwq_io.order(len(train["tokens"]))
import re
def block_keys(b):
    lo, hi = map(int, b.split("-")); return [k for k in orig if lo <= int(re.search(r"layers\.(\d+)\.", k).group(1)) <= hi]

def sr_bf16(v):  # unbiased stochastic rounding of float32 to bfloat16; gradient passes straight through
    u = v.view(mx.uint32); noise = mx.random.randint(0, 65536, v.shape).astype(mx.uint32)
    r = ((u + noise) & mx.array(0xFFFF0000, dtype=mx.uint32)).view(mx.float32)
    return v + mx.stop_gradient(r - v)
def loss_fn(p, ids, tid, tlp, ltp):
    cast = (lambda v: sr_bf16(v).astype(mx.bfloat16)) if a.sr else (lambda v: v.astype(mx.bfloat16))
    lm.update(tree_unflatten([(k, cast(v)) for k, v in p.items()]))
    lg = lm(ids).logits[:, :-1].astype(mx.float32)
    s = mx.take_along_axis(lg, tid, axis=-1) - mx.logsumexp(lg, axis=-1, keepdims=True)
    ltq = mx.log(mx.maximum(-mx.expm1(mx.logsumexp(s, axis=-1)), kl.TAIL_FLOOR))
    return ((mx.exp(tlp) * (tlp - s)).sum(-1) + mx.exp(ltp) * (ltp - ltq)).mean()
vg = mx.value_and_grad(loss_fn)
def micro(params, j):
    return vg(params, mx.array(train["tokens"][j:j + 1]), mx.array(train["ref_ids"][j:j + 1]),
              mx.array(train["ref_logp"][j:j + 1]), mx.array(tail_p[j:j + 1]))

allidx = list(range(len(held["tokens"])))
def summarize_kl(v):
    cats = [str(held["cats"][i]) for i in allidx]
    return {"mean_kl": float(v.mean()), "by_category": {c: float(v[[k for k, x in enumerate(cats) if x == c]].mean()) for c in sorted(set(cats))}}
if not a.poc:
    lm.update(tree_unflatten(list(orig.items()))); control = summarize_kl(subset_kl(allidx))
    emit({"kind": "control_full", "subset_n": len(allidx), **control, "seconds": round(time.time() - T0)})

steps = a.steps or a.seqs_per_block // a.accum
for bi, b in enumerate(a.blocks.split(",")):
    keys = block_keys(b); ste(); mx.clear_cache(); mx.reset_peak_memory(); t0 = time.time()
    params = {k: orig[k].astype(mx.float32) for k in keys}
    opt = optim.Adam(learning_rate=a.lr, bias_correction=True); opt.init(params)
    base = bi * a.seqs_per_block; seq_t = []
    for it in range(steps):
        opt.learning_rate = a.lr * min(1.0, (it + 1) / a.warmup)
        g_sum, ls = None, []
        for m in range(a.accum):
            t = time.time(); l, g = micro(params, int(seq[base + it * a.accum + m])); mx.eval(l, g); ls.append(float(l)); seq_t.append(time.time() - t)
            g_sum = g if g_sum is None else {k: g_sum[k] + g[k] for k in g}
        params = opt.apply_gradients({k: v / a.accum for k, v in g_sum.items()}, params); mx.eval(params, opt.state)
        peak = mx.get_peak_memory() / 2**30
        emit({"kind": "step", "block": b, "step": it, "loss_mean": float(np.mean(ls)), "seq_s_mean": round(float(np.mean(seq_t[-a.accum:])), 2), "peak_gib": round(peak, 2)})
        if it == 4:
            steady = float(np.mean(seq_t[a.accum:])); allm = float(np.mean(seq_t))
            chk = {"kind": "check", "block": b, "seq_s_steps1to4": round(steady, 2), "seq_s_steps0to4": round(allm, 2), "peak_gib": round(peak, 2),
                   "limit_seq_s": a.max_seq_s, "limit_peak_gib": a.max_peak_gib, "pass": bool(steady <= a.max_seq_s and peak <= a.max_peak_gib)}
            emit(chk)
            if not chk["pass"]: emit({"kind": "abort", "reason": "step-5 check failed"}); sys.exit(4)
            if a.poc: emit({"kind": "poc_done", "block": b}); sys.exit(0)
    final = {k: (sr_bf16(v) if a.sr else v).astype(mx.bfloat16) for k, v in params.items()}  # one rounding; later blocks see it frozen
    lm.update(tree_unflatten(list(final.items()))); mx.eval(final)
    if a.ckpt_dir:
        Path(a.ckpt_dir).mkdir(parents=True, exist_ok=True); mx.save_safetensors(str(Path(a.ckpt_dir) / f"block-{b}.safetensors"), final)
    emit({"kind": "block_done", "block": b, "steps": steps, "sequences": steps * a.accum, "peak_gib": round(mx.get_peak_memory() / 2**30, 2),
          "bf16_changed_share": float(np.mean([float(mx.mean((final[k] != orig[k]).astype(mx.float32))) for k in keys])), "seconds": round(time.time() - t0)})
    del params, opt, g_sum; mx.clear_cache()

r = summarize_kl(subset_kl(allidx))
rel = (r["mean_kl"] - control["mean_kl"]) / control["mean_kl"]; wrel = r["by_category"]["wikitext"] / control["by_category"]["wikitext"] - 1
emit({"kind": "final_eval", "subset_n": len(allidx), **r, "control_mean_kl": control["mean_kl"], "control_by_category": control["by_category"],
      "rel_change": rel, "wikitext_rel_change": wrel, "kill_rule_pass": bool(rel <= -a.min_gain),
      "candidate_gate": {"mean_at_or_below_ref": bool(r["mean_kl"] <= a.ref_oqh), "ref": a.ref_oqh, "wikitext_at_least_min_gain_below": bool(wrel <= -a.min_gain)},
      "seconds": round(time.time() - T0)})
