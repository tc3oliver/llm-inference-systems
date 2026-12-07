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
ap.add_argument("--layers", default="30-39"); ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--accum", type=int, default=4); ap.add_argument("--warmup", type=int, default=4)
ap.add_argument("--settings", default="lr1e-7:1e-7,lr1e-6:1e-6,lr3e-6:3e-6,sr1e-6:1e-6:sr", help="name:lr[:sr],...")
ap.add_argument("--max-ste-kl", type=float, default=1e-4); ap.add_argument("--budget-min", type=float, default=60)
ap.add_argument("--limit-gib", type=float, default=51)
ap.add_argument("--score-subsets", default="A", help="comma list of A,B (16 held-out sequences each, disjoint)")
ap.add_argument("--skip-cost", action="store_true"); ap.add_argument("--eval-at", default="", help="stage d(b): optimizer steps for a full 64-sequence score, e.g. 100,200; the run stops at the last")
ap.add_argument("--ckpt-dir", default=""); ap.add_argument("--max-seq-s", type=float, default=0, help="stop if the mean seconds per sequence over the first 5 steps exceed this")
ap.add_argument("--min-gain", type=float, default=0.03)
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

# --- trainable set ----------------------------------------------------------------------------------------------
lo, hi = map(int, a.layers.split("-")); assert lo >= 2
lm.freeze(); n = 0
for nm, m in tree_flatten(lm.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module)):
    if any(f"layers.{i}." in nm for i in range(lo, hi + 1)) and type(m).__name__ == "QuantizedSwitchLinear" and getattr(m, "mode", None) == "affine":
        m.unfreeze(keys=["scales", "biases"], recurse=False); n += 1
tp = dict(tree_flatten(lm.trainable_parameters())); assert n == 3 * (hi - lo + 1) and len(tp) == 2 * n
orig = {k: v for k, v in tp.items()}  # bf16 originals
from mlx_lm.tuner.trainer import grad_checkpoint
grad_checkpoint(lm.model.layers[0]); lm.train()
tail_p = kl.tail_logmass(train["ref_logp"]).astype(np.float32)
seq = dwq_io.order(len(train["tokens"]))

def sr_bf16(v):  # unbiased stochastic rounding of float32 to bfloat16; gradient passes straight through
    u = v.view(mx.uint32); noise = mx.random.randint(0, 65536, v.shape).astype(mx.uint32)
    r = ((u + noise) & mx.array(0xFFFF0000, dtype=mx.uint32)).view(mx.float32)
    return v + mx.stop_gradient(r - v)
def loss_fn(p, ids, tid, tlp, ltp, sr):
    cast = (lambda v: sr_bf16(v).astype(mx.bfloat16)) if sr else (lambda v: v.astype(mx.bfloat16))
    lm.update(tree_unflatten([(k, cast(v)) for k, v in p.items()]))
    lg = lm(ids).logits[:, :-1].astype(mx.float32)
    s = mx.take_along_axis(lg, tid, axis=-1) - mx.logsumexp(lg, axis=-1, keepdims=True)
    ltq = mx.log(mx.maximum(-mx.expm1(mx.logsumexp(s, axis=-1)), kl.TAIL_FLOOR))
    return ((mx.exp(tlp) * (tlp - s)).sum(-1) + mx.exp(ltp) * (ltp - ltq)).mean()
vg = mx.value_and_grad(loss_fn)
def micro(params, j, sr):
    return vg(params, mx.array(train["tokens"][j:j + 1]), mx.array(train["ref_ids"][j:j + 1]),
              mx.array(train["ref_logp"][j:j + 1]), mx.array(tail_p[j:j + 1]), sr)

# --- c2 cost: one micro step on the plain path against the wrapped path, same layers ----------------------------------
params = {k: v.astype(mx.float32) for k, v in orig.items()}
for name, setter in (() if a.skip_cost else (("plain", plain), ("ste", ste))):
    setter(); ts = []
    mx.reset_peak_memory()
    for r in range(3):
        t = time.time(); l, g = micro(params, int(seq[r]), False); mx.eval(l, g); ts.append(round(time.time() - t, 2))
    gn = float(mx.sqrt(sum((v.astype(mx.float32) ** 2).sum() for v in g.values())))
    emit({"kind": "cost", "path": name, "micro_fwd_bwd_s": ts, "peak_gib": round(mx.get_peak_memory() / 2**30, 2), "grad_norm": gn,
          "finite": bool(np.isfinite(gn)), "trainable_elems": int(sum(v.size for v in params.values()))})
    del g; mx.clear_cache()

# --- c3 / d ---------------------------------------------------------------------------------------------------------
subs = [x for x in a.score_subsets.split(",") if x]
lm.update(tree_unflatten(list(orig.items())))
control = {}
for k in subs:
    v = subset_kl(SUBSETS[k]); control[k] = summarize_kl(SUBSETS[k], v)
    emit({"kind": "control", "subset": k, "subset_n": len(SUBSETS[k]), **control[k], "seconds": round(time.time() - T0)})
evals = [int(x) for x in a.eval_at.split(",") if x]
if evals:
    allidx = list(range(len(held["tokens"]))); cfull = summarize_kl(allidx, subset_kl(allidx))
    emit({"kind": "control_full", "subset_n": len(allidx), **cfull, "seconds": round(time.time() - T0)})
def export(params, sr):  # one rounding, as an export would do
    return {k: (sr_bf16(v) if sr else v).astype(mx.bfloat16) for k, v in params.items()}
last = 0; full_hist = {}
for spec in a.settings.split(","):
    f = spec.split(":"); name, lr, sr = f[0], float(f[1]), len(f) > 2 and f[2] == "sr"
    if (time.time() - T0) / 60 + last / 60 > a.budget_min:
        emit({"kind": "skipped", "setting": name, "reason": "projected time over the budget"}); continue
    t0 = time.time(); ste()
    params = {k: v.astype(mx.float32) for k, v in orig.items()}
    opt = optim.Adam(learning_rate=lr, bias_correction=True); opt.init(params)
    seq_t = []
    for it in range(a.steps):
        opt.learning_rate = lr * min(1.0, (it + 1) / a.warmup)
        g_sum, ls = None, []
        for m in range(a.accum):
            t = time.time(); l, g = micro(params, int(seq[it * a.accum + m]), sr); mx.eval(l, g); ls.append(float(l)); seq_t.append(time.time() - t)
            g_sum = g if g_sum is None else {k: g_sum[k] + g[k] for k in g}
        params = opt.apply_gradients({k: v / a.accum for k, v in g_sum.items()}, params); mx.eval(params, opt.state)
        emit({"kind": "step", "setting": name, "step": it, "loss_mean": float(np.mean(ls)), "lr": lr, "stochastic_rounding": sr,
              "seq_s_mean": round(float(np.mean(seq_t[-a.accum:])), 2), "peak_gib": round(mx.get_peak_memory() / 2**30, 2)})
        if it == 4 and a.max_seq_s and np.mean(seq_t) > a.max_seq_s:
            emit({"kind": "abort", "reason": f"mean {np.mean(seq_t):.1f} s per sequence over 5 steps exceeds {a.max_seq_s}"}); sys.exit(4)
        if it + 1 in evals:
            final = export(params, sr); lm.update(tree_unflatten(list(final.items()))); mx.eval(final)
            if a.ckpt_dir:
                Path(a.ckpt_dir).mkdir(parents=True, exist_ok=True); mx.save_safetensors(str(Path(a.ckpt_dir) / f"master-step{it + 1}.safetensors"), params, metadata={"step": str(it + 1)})
            r = summarize_kl(allidx, subset_kl(allidx)); full_hist[it + 1] = r["mean_kl"]
            emit({"kind": "full_eval", "setting": name, "step": it + 1, "subset_n": len(allidx), **r, "control_mean_kl": cfull["mean_kl"],
                  "control_by_category": cfull["by_category"], "rel_change": (r["mean_kl"] - cfull["mean_kl"]) / cfull["mean_kl"], "seconds": round(time.time() - T0)})
            if it + 1 == evals[0] and r["mean_kl"] > cfull["mean_kl"] * (1 - a.min_gain):
                emit({"kind": "abort", "reason": "kill rule: first full eval is not at least the minimum gain below the control"}); sys.exit(5)
            if it + 1 == evals[-1] and len(evals) > 1 and r["mean_kl"] > full_hist[evals[0]]:
                emit({"kind": "abort", "reason": "kill rule: the last full eval is worse than the first"}); sys.exit(6)
            if it + 1 == evals[-1]: break
    final = export(params, sr); lm.update(tree_unflatten(list(final.items()))); mx.eval(final)
    row = {"kind": "setting", "setting": name, "lr": lr, "stochastic_rounding": sr, "steps": a.steps, "accum": a.accum,
           "bf16_changed_share": float(np.mean([float(mx.mean((final[k] != orig[k]).astype(mx.float32))) for k in params]))}
    for k in subs:
        r = summarize_kl(SUBSETS[k], subset_kl(SUBSETS[k]))
        row["subset_" + k] = {**r, "subset_n": len(SUBSETS[k]), "control_mean_kl": control[k]["mean_kl"], "control_by_category": control[k]["by_category"],
                              "rel_change": (r["mean_kl"] - control[k]["mean_kl"]) / control[k]["mean_kl"]}
    row["seconds"] = round(time.time() - t0); emit(row)
    last = time.time() - t0
    lm.update(tree_unflatten(list(orig.items())))
