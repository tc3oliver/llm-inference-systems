"""reference / score commands. Needs mlx and an oMLX checkout (OMLX_SRC if not importable).

reference: stream the BF16 checkpoint one decoder layer at a time (oMLX's
calibration sourcer), keep per-position top-k log-probs. score: run a
quantized checkpoint on the same tokens and compare. Cache holds token ids and
numeric arrays only, never text.
"""

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import corpus, kl

DEFAULT_CACHE = Path(os.environ.get("QUANT_KL_CACHE", "~/.cache/quant-kl")).expanduser()


def _oq():
    if os.environ.get("OMLX_SRC"):
        sys.path.insert(0, os.environ["OMLX_SRC"])
    from omlx import oq

    oq._qwen4_exp_apply_compat_patch()
    return oq


def _tokenize(source: Path, n_seq: int, seq_len: int, seed: int, wiki_split: str = "test", wiki_pages: int = 3,
              categories=corpus.CATEGORIES):
    from mlx_lm.tokenizer_utils import load

    tok = load(source, {"trust_remote_code": True})
    toks, cats = [], []
    for cat, text in corpus.build_texts(n_seq, seed, categories, wiki_split=wiki_split, wiki_pages=wiki_pages):
        ids = tok.encode(text)
        if len(ids) < seq_len:
            raise RuntimeError(f"{cat} text gave {len(ids)} < {seq_len} tokens; lower --seq-len")
        toks.append(ids[:seq_len])
        cats.append(cat)
    return np.array(toks, dtype=np.int32), np.array(cats)


def _logit_stats(mx, logits, next_ids, k=0, gather=None):
    """Per-position stats of [B,T,V] logits in float32; all outputs are mx arrays."""
    logits = logits.astype(mx.float32)
    lse = mx.logsumexp(logits, axis=-1)
    out = {
        "lse": lse,
        "tgt": mx.take_along_axis(logits, next_ids[..., None], axis=-1)[..., 0] - lse,
        "argmax": mx.argmax(logits, axis=-1),
    }
    if k:
        part = mx.argpartition(-logits, k - 1, axis=-1)[..., :k]
        vals = mx.take_along_axis(logits, part, axis=-1)
        order = mx.argsort(-vals, axis=-1)
        gather = mx.take_along_axis(part, order, axis=-1)
        out["ids"] = gather
    if gather is not None:
        out["logp"] = mx.take_along_axis(logits, gather, axis=-1) - lse[..., None]
    return out


def reference(a):
    import mlx.core as mx

    oq = _oq()
    src = Path(a.source)
    idx = src / "model.safetensors.index.json"
    if not idx.exists():
        sys.exit("no model.safetensors.index.json: download incomplete")
    shards = set(json.load(open(idx))["weight_map"].values())
    missing = [s for s in shards if not (src / s).exists()]
    if missing:
        sys.exit(f"{len(missing)} of {len(shards)} shards missing; download incomplete")

    t0 = time.time()
    tokens, cats = _tokenize(src, a.n_seq, a.seq_len, a.seed, a.wiki_split, a.wiki_pages, tuple(a.categories.split(",")))
    config = json.load(open(src / "config.json"))
    ids = mx.array(tokens)
    embed_w = oq._streamed_embed_weight(src, config)
    inputs, masks, pos = oq._streamed_qwen4_exp_state(config, ids, embed_w[ids])
    del embed_w
    ranges = oq._stream_round_micro_ranges(0, len(tokens), a.micro_batch)
    work = [inputs[lo:hi] for lo, hi in ranges]
    mx.eval(work)

    for li, block, _ in oq._iter_streamed_layer_blocks(src, config):
        for s, (lo, hi) in enumerate(ranges):
            work[s] = block(work[s], ids[lo:hi], mask=masks[li], cache=None, position_ids=pos[lo:hi])
            mx.eval(work[s])
        del block
        mx.clear_cache()
        print(f"layer {li + 1}/{config['text_config']['num_hidden_layers']} "
              f"{time.time() - t0:.0f}s peak {mx.get_peak_memory() / 1e9:.1f}GB", flush=True)

    # Final hyper-connection mixer + lm_head, loaded the same lazy way.
    args, layer_cls = oq._streamed_text_args(src, config)
    lang = sys.modules[layer_cls.__module__]
    dp = oq._streamed_source_plan(src, config)
    mixer = lang.Qwen4ExpGatedResidual(args, use_combine=False)
    pre = "language_model.model.hyper_connection_mixer."
    mixer.load_weights([(k[len(pre):], dp.pop(k)) for k in sorted(dp) if k.startswith(pre)])
    head = dp.pop("language_model.lm_head.weight")
    mx.eval(mixer.parameters(), head)

    res = {k: [] for k in ("ids", "logp", "lse", "tgt")}
    for s, (lo, hi) in enumerate(ranges):
        for j in range(hi - lo):
            logits = (mixer(work[s][j : j + 1]) @ head.T)[:, :-1]
            st = _logit_stats(mx, logits, ids[lo + j : lo + j + 1, 1:], k=a.k)
            mx.eval(st)
            for key in res:
                res[key].append(np.array(st[key][0]))
    out = {k: np.stack(v) for k, v in res.items()}
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "reference.npz", tokens=tokens, cats=cats,
             ref_ids=out["ids"].astype(np.int32), ref_logp=out["logp"],
             ref_lse=out["lse"], ref_tgt=out["tgt"])
    json.dump({"seed": a.seed, "n_seq": a.n_seq, "seq_len": a.seq_len, "k": a.k,
               "wiki_split": a.wiki_split, "seconds": time.time() - t0, "peak_gb": mx.get_peak_memory() / 1e9},
              open(dest / "meta.json", "w"))
    print(f"done {time.time() - t0:.0f}s peak {mx.get_peak_memory() / 1e9:.1f}GB")


def score(a):
    import mlx.core as mx

    oq = _oq()
    ref = np.load(Path(a.cache) / "reference.npz")
    tokens, cats = ref["tokens"], ref["cats"]
    model_dir = Path(a.model)
    config = json.load(open(model_dir / "config.json"))
    from omlx.utils.model_loading import maybe_apply_pre_load_patches
    maybe_apply_pre_load_patches(str(model_dir), for_vlm=True)
    from mlx_vlm.utils import load_model

    # oQh tensors need load_weights wrapped to swap in oQh modules first.
    from omlx.oqh import loading as oqh_loading

    oqh_loading.require_native(config)
    oqh_loading.install_load_hook()

    _, layer_cls = oq._streamed_text_args(model_dir, config)
    sys.modules[layer_cls.__module__].configure_ple_runtime(model_dir, mode=a.ple_mode)
    lm = load_model(model_dir, lazy=True, strict=False).language_model

    cols = {k: [] for k in ("kl", "match", "nll_c")}
    t0 = time.time()
    for i in range(len(tokens)):
        ids = mx.array(tokens[i : i + 1])
        logits = lm(ids).logits[:, :-1]
        st = _logit_stats(mx, logits, ids[:, 1:], gather=mx.array(ref["ref_ids"][i : i + 1]))
        mx.eval(st)
        cols["kl"].append(kl.topk_kl(ref["ref_logp"][i], np.array(st["logp"][0])))
        cols["match"].append(np.array(st["argmax"][0]) == ref["ref_ids"][i][:, 0])
        cols["nll_c"].append(-np.array(st["tgt"][0]))
        mx.clear_cache()
    peak = mx.get_peak_memory() / 1e9

    def row(sel):
        return kl.summarize(np.concatenate([cols["kl"][i] for i in sel]),
                            np.concatenate([cols["match"][i] for i in sel]),
                            -np.concatenate([ref["ref_tgt"][i] for i in sel]),
                            np.concatenate([cols["nll_c"][i] for i in sel]))

    rows = [{"model": model_dir.name, "category": "all", **row(range(len(tokens)))}]
    rows += [{"model": model_dir.name, "category": c, **row(np.flatnonzero(cats == c))}
             for c in sorted(set(cats))]
    if a.per_seq:  # optional: per-sequence means for paired bootstrap; cats lets a reader group them
        np.savez(a.per_seq, kl=np.array([c.mean() for c in cols["kl"]]), top1=np.array([c.mean() for c in cols["match"]]),
                 cats=cats)
    with open(a.out, "a") as f:
        for r in rows:
            r.update(k=int(ref["ref_logp"].shape[-1]), peak_gb=peak, seconds=time.time() - t0)
            f.write(json.dumps(r) + "\n")
            print(r["category"], f"KL {r['kl_mean']:.5f} p99 {r['kl_p99']:.4f} top1 {r['top1_agreement']:.4f}")


def main():
    p = argparse.ArgumentParser(prog="quant_kl")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--source", required=True)
    r.add_argument("--out", default=str(DEFAULT_CACHE))
    r.add_argument("--n-seq", type=int, default=64)
    r.add_argument("--seq-len", type=int, default=512)
    r.add_argument("--k", type=int, default=64)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--categories", default=",".join(corpus.CATEGORIES), help="comma list from code,tool_json,prose,wikitext")
    r.add_argument("--wiki-split", default="test", help="wikitext-2 split; a training cache must not use test")
    r.add_argument("--wiki-pages", type=int, default=3, help="pages of 100 rows fetched, from offset 0")
    r.add_argument("--micro-batch", type=int, default=8)
    r.set_defaults(fn=reference)
    s = sub.add_parser("score")
    s.add_argument("--cache", default=str(DEFAULT_CACHE))
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--ple-mode", default="mmap")
    s.add_argument("--per-seq", default=None, help="also write per-sequence mean KL and top-1 to this .npz")
    s.set_defaults(fn=score)
    for name, fn_name in (("vllm-reference", "reference"), ("vllm-score", "score")):
        v = sub.add_parser(name, help="vLLM backend (see vllm_backend.py); no MLX needed")
        v.add_argument("--model", required=True)
        v.add_argument("--max-num-seqs", type=int, default=1, help="1 = every sequence alone, batch-independent (see quality-instrument.md)")
        v.add_argument("--enforce-eager", action="store_true")
        v.add_argument("--gpu-mem", type=float, default=0.85)
        v.add_argument("--seq-len", type=int, default=512)
        if fn_name == "reference":
            v.add_argument("--out", default=str(DEFAULT_CACHE))
            v.add_argument("--n-seq", type=int, default=64)
            v.add_argument("--k", type=int, default=64)
            v.add_argument("--seed", type=int, default=0)
            v.add_argument("--wiki-split", default="test")
            v.add_argument("--wiki-pages", type=int, default=3)
        else:
            v.add_argument("--cache", default=str(DEFAULT_CACHE))
            v.add_argument("--out-file", required=True)
            v.add_argument("--label")
            v.add_argument("--chunk", type=int, default=64, help="sequences submitted per generate() call")
        v.set_defaults(fn=lambda a, n=fn_name: getattr(importlib.import_module(".vllm_backend", __package__), n)(a))
    a = p.parse_args()
    a.fn(a)
