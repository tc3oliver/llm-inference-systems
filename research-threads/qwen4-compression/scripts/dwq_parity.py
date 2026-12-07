# dwq-diagnosis.md a2: does the plain-MLX forward training goes through match the fused forward `quant_kl score` uses?
# Forward only, GPU. Run from the repository root with OMLX_SRC set, through the GPU lock:
#   dwq_parity.py --model <dir> --cache <held-out cache> --n 4 --out rows.jsonl
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.environ["OMLX_SRC"]); sys.path.insert(0, os.getcwd())
import numpy as np, mlx.core as mx
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--cache", required=True)
ap.add_argument("--n", type=int, default=4); ap.add_argument("--out", required=True)
a = ap.parse_args()
md = Path(a.model); config = json.load(open(md / "config.json"))
from omlx.utils.model_loading import maybe_apply_pre_load_patches
maybe_apply_pre_load_patches(str(md), for_vlm=True)
from omlx.oqh import loading as ol
ol.require_native(config); ol.install_load_hook()
from mlx_vlm.utils import load_model
from tools.quant_kl import cli, kl
_, layer_cls = cli._oq()._streamed_text_args(md, config)
sys.modules[layer_cls.__module__].configure_ple_runtime(md, mode="mmap")
_lm = __import__("mlx_vlm.models.qwen4_exp.language", fromlist=["x"])
lm = load_model(md, lazy=True, strict=False).language_model
ref = np.load(Path(a.cache) / "reference.npz")
saved = (_lm.hc_fused._DISABLED, _lm.attn_fused.ready, _lm.attn_fused.prep_ready)

def path(hc, attn):  # the same two switches dwq_train.py flips, separately
    _lm.hc_fused._DISABLED = saved[0] if hc else True
    _lm.attn_fused.ready, _lm.attn_fused.prep_ready = saved[1:] if attn else ((lambda *x, **k: False),) * 2

def logp(i):
    ids = mx.array(ref["tokens"][i:i + 1]); lg = lm(ids).logits[:, :-1].astype(mx.float32)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True); mx.eval(lp); return lp

CONFIGS = {"fused": (True, True), "no_hc": (False, True), "no_attn": (True, False), "plain": (False, False)}
rows = []
for i in (int(x) for x in np.linspace(0, len(ref['tokens']) - 16, a.n)):  # one per category: the cache is grouped by category
    t = time.time(); rid = mx.array(ref["ref_ids"][i:i + 1]); lps = {}
    for name, (hc, attn) in CONFIGS.items():
        path(hc, attn); lps[name] = logp(i)
    row = {"seq": i, "category": str(ref["cats"][i])}
    for name, l in lps.items():
        row["kl_ref_" + name] = float(kl.topk_kl(ref["ref_logp"][i], np.array(mx.take_along_axis(l, rid, axis=-1)[0])).mean())
        if name != "fused":  # full vocabulary
            row["kl_fused_to_" + name] = float((mx.exp(lps["fused"]) * (lps["fused"] - l)).sum(-1).mean())
            row["top1_agree_fused_" + name] = float((mx.argmax(lps["fused"], -1) == mx.argmax(l, -1)).astype(mx.float32).mean())
    row["seconds"] = round(time.time() - t, 1); rows.append(row); print(json.dumps(row), flush=True)
    mx.clear_cache()
with open(a.out, "a") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
