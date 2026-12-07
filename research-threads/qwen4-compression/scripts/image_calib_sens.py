"""Per-layer qdq sensitivity of Qwen4 under text-only and image+text calibration boundaries (image-calibration.md).

    OMLX_SRC=<research oMLX checkout> python image_calib_sens.py --source <BF16 Qwen4 dir> --out <jsonl> [--layers N] [--n 32]
                                                                  [--seeds 0 1 2] [--device cpu]

One streamed pass over the decoder blocks of the BF16 source. Each block is loaded once and scored against every arm's
boundary state: arm T (text only, seed s) and arm M (one 448 px image of the vision eval's synthetic renders in front
of the text, seed s). The statistic is the one `omlx.oq._streamed_sensitivity_layer` computes: relative MSE between the
float block output and the output after a temporary quantize-dequantize with the oQ level-4 predicate. Positions are
sequential (no 3-axis image grid), as in the quantizer's own Qwen4 boundary. No image or text is written to disk.
Rows: {arm, seed, layer, score, score_image, score_text} (score_image / score_text only for M; null otherwise).
"""
import argparse, json, os, sys
sys.path.insert(0, os.environ["OMLX_SRC"])
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import numpy as np
import mlx.core as mx

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=32); ap.add_argument("--seq", type=int, default=512)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--layers", type=int, default=0)
ap.add_argument("--device", default="gpu"); ap.add_argument("--dataset", default="code_multilingual")
a = ap.parse_args()
if a.device == "cpu": mx.set_default_device(mx.cpu)
from pathlib import Path
import omlx.oq as oq
from omlx.utils.model_loading import maybe_apply_pre_load_patches
src = Path(a.source); config = json.load(open(src / "config.json"))
oq._qwen4_exp_apply_compat_patch()
LEVEL = 4
from mlx_lm.tokenizer_utils import load as load_tok
tok = load_tok(src, {"trust_remote_code": True})
IMG, VS, VE = (config[k] for k in ("image_token_id", "vision_start_token_id", "vision_end_token_id"))

# --- image embeddings from the BF16 vision tower (lazy load: only the tower's tensors are read) ---
maybe_apply_pre_load_patches(str(src), for_vlm=True)
from mlx_vlm.utils import load_model
from transformers import AutoImageProcessor
from PIL import Image
import io
from evals.tasks import vision_case
proc = AutoImageProcessor.from_pretrained(str(src), trust_remote_code=True)
vlm = load_model(src, lazy=True, strict=False)
embed_w = oq._streamed_embed_weight(src, config)

def image_tokens(i, seed):
    png, _q, _a, _k = vision_case(i, seed)
    im = Image.open(io.BytesIO(png)).convert("RGB").resize((448, 448))
    o = proc(images=[im], return_tensors="np")
    feats, _ = vlm.vision_tower(mx.array(o["pixel_values"]).astype(mx.bfloat16), mx.array(o["image_grid_thw"]))
    mx.eval(feats); return feats  # [196, hidden]

def build_arm(seed, with_image):
    mx.random.seed(seed)
    oq._CALIB_SAMPLE_SEED = seed  # the corpus draw reads this constant, not mx.random.seed: without it every seed draws the same text
    ids = oq._load_calibration_data(tok, dataset=a.dataset, num_samples=a.n, seq_length=a.seq)
    ids = np.array(ids)
    mask = np.zeros(ids.shape, dtype=bool)
    if with_image:
        feats = [image_tokens(i, seed) for i in range(a.n)]
        k = feats[0].shape[0]
        ids = np.concatenate([np.full((a.n, 1), VS), np.full((a.n, k), IMG), np.full((a.n, 1), VE), ids[:, : a.seq - k - 2]], 1)
        mask[:, 1 : 1 + k] = True
    ids_mx = mx.array(ids.astype(np.int32))
    emb = oq._streamed_embed(embed_w, ids_mx, config)
    if with_image:
        emb = mx.concatenate([emb[:, :1], mx.stack(feats).astype(emb.dtype), emb[:, 1 + k :]], 1)
    inputs, layer_masks, position_ids = oq._streamed_qwen4_exp_state(config, ids_mx, emb)
    mx.eval(inputs)
    return {"arm": "M" if with_image else "T", "seed": seed, "inputs": inputs, "layer_masks": layer_masks,
            "pos": oq._streamed_qwen4_exp_slot_state(ids_mx, position_ids, 0, a.n), "img": mx.array(mask)}

states = [build_arm(s, w) for s in a.seeds for w in (False, True)]
del embed_w; mx.clear_cache()
print("arms", [(s["arm"], s["seed"]) for s in states], "image positions per M sequence", int(states[1]["img"][0].sum()), flush=True)

rows = []
for layer_idx, block, _moe in oq._iter_streamed_layer_blocks(src, config, trust_remote_code=True):
    if a.layers and layer_idx >= a.layers: break
    outs = []
    for st in states:
        out, _ = oq._forward_layer_result(block, st["inputs"], st["layer_masks"][layer_idx], st["pos"], layer_idx=layer_idx)
        mx.eval(out); outs.append(out)
    saved = oq._temporary_quantize_block(block, config, LEVEL, oq._OQ_DEFAULT_GROUP_SIZE, layer_idx=layer_idx)
    try:
        for st, of in zip(states, outs):
            oq_, _ = oq._forward_layer_result(block, st["inputs"], st["layer_masks"][layer_idx], st["pos"], layer_idx=layer_idx)
            err = ((of - oq_) ** 2).astype(mx.float32).sum(-1); mag = (of ** 2).astype(mx.float32).sum(-1)  # [n, T]
            tot = (err.sum() / mx.maximum(mag.sum(), 1e-10))
            if st["arm"] == "M":
                m = st["img"]; nm = mx.logical_not(m); im = (err * m).sum() / mx.maximum((mag * m).sum(), 1e-10)
                tx = (err * nm).sum() / mx.maximum((mag * nm).sum(), 1e-10)
                mx.eval(tot, im, tx); r = (tot.item(), im.item(), tx.item())
            else:
                mx.eval(tot); r = (tot.item(), None, None)
            rows.append({"arm": st["arm"], "seed": st["seed"], "layer": layer_idx, "score": r[0], "score_image": r[1], "score_text": r[2]})
    finally:
        oq._restore_saved_weights(block, saved)
    for st, of in zip(states, outs): st["inputs"] = of
    del block; mx.clear_cache()
    print("layer", layer_idx, "done; peak GB", round(mx.get_peak_memory() / 1e9, 1), flush=True)
with open(a.out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
