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


hidden_dtype = [""]


def _hidden_to_np(mx, h):
    """Final-norm hidden states in their native dtype; bfloat16 is kept bit-exact as uint16."""
    hidden_dtype[0] = str(h.dtype)
    return np.array(h.view(mx.uint16)) if h.dtype == mx.bfloat16 else np.array(h)


def _hidden_from_np(mx, h, dtype: str):
    return mx.array(h).view(mx.bfloat16) if dtype == "mlx.core.bfloat16" else mx.array(h)


def _load_head(oq, src: Path):
    """lm_head weight of the BF16 source, read lazily from its shard (about 1 GB)."""
    config = json.load(open(src / "config.json"))
    dp = oq._streamed_source_plan(src, config)
    return dp.pop("language_model.lm_head.weight")


def _full_kl_seq(mx, ref_h, head, cand_logits, chunk=128):
    """Exact per-position KL(ref||cand) over the whole vocabulary, float32 logits, chunked over positions.

    The reference distribution is recomputed from the stored bf16 hidden states and the BF16 lm_head, which is
    the same matmul the reference run did, so nothing is stored at reduced precision. Returns [T] numpy.
    """
    out = []
    for lo in range(0, ref_h.shape[0], chunk):
        r = (ref_h[lo : lo + chunk] @ head.T).astype(mx.float32)
        c = cand_logits[lo : lo + chunk].astype(mx.float32)
        lr = r - mx.logsumexp(r, axis=-1, keepdims=True)
        lc = c - mx.logsumexp(c, axis=-1, keepdims=True)
        v = (mx.exp(lr) * (lr - lc)).sum(axis=-1)
        mx.eval(v)
        out.append(np.array(v))
    return np.concatenate(out)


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
    z_role, r_lo = "", 0
    if a.tokens:  # token ids and categories built by tools.quant_kl.splits; no text is read here
        z = np.load(a.tokens, allow_pickle=False)
        tokens, cats = z["tokens"].astype(np.int32), z["cats"]
        z_role = z["role"] if "role" in z.files else ""
        if a.range:  # a shard of the file, so a long reference run fits one lock hold; score's per-seq output keeps the global index
            r_lo, r_hi = (int(x) for x in a.range.split(":"))
            tokens, cats = tokens[r_lo:r_hi], cats[r_lo:r_hi]
    else:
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
    hidden = []
    for s, (lo, hi) in enumerate(ranges):
        for j in range(hi - lo):
            h = mixer(work[s][j : j + 1])[:, :-1]
            logits = h @ head.T
            if a.save_hidden:
                hidden.append(_hidden_to_np(mx, h[0]))
            st = _logit_stats(mx, logits, ids[lo + j : lo + j + 1, 1:], k=a.k)
            mx.eval(st)
            for key in res:
                res[key].append(np.array(st[key][0]))
    out = {k: np.stack(v) for k, v in res.items()}
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    if a.save_hidden:  # a rebuilt reference must still reproduce its own top-k from the stored hidden states
        worst = 0.0
        for i, h in enumerate(hidden):
            lg = (_hidden_from_np(mx, h, hidden_dtype[0]) @ head.T).astype(mx.float32)
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            got = np.array(mx.take_along_axis(lp, mx.array(out["ids"][i]), axis=-1))
            worst = max(worst, float(np.abs(got - out["logp"][i]).max()))
        print(f"hidden-state check: max abs log-prob difference {worst:.3g}")
        if worst > 1e-5:
            sys.exit(f"hidden-state check FAILED ({worst:.3g}): stored hidden states do not reproduce the reference; cache not written")
    extra = {"ref_hidden": np.stack(hidden), "ref_hidden_dtype": np.array(hidden_dtype[0])} if a.save_hidden else {}
    np.savez(dest / "reference.npz", tokens=tokens, cats=cats,
             ref_ids=out["ids"].astype(np.int32), ref_logp=out["logp"],
             ref_lse=out["lse"], ref_tgt=out["tgt"], seq_offset=np.array(r_lo), **extra)
    json.dump({"seed": a.seed, "n_seq": len(tokens), "seq_len": int(tokens.shape[1]), "k": a.k,
               "wiki_split": a.wiki_split, "hidden_saved": bool(a.save_hidden), "role": str(z_role), "seconds": time.time() - t0, "peak_gb": mx.get_peak_memory() / 1e9},
              open(dest / "meta.json", "w"))
    print(f"done {time.time() - t0:.0f}s peak {mx.get_peak_memory() / 1e9:.1f}GB")


LEDGER = Path(__file__).resolve().parents[2] / "research-threads/qwen4-uncensored/data/splits-v1-final-ledger.jsonl"


def _final_guard(a, model_name: str):
    """The final set is scored once per checkpoint: refuse a checkpoint+shard already in the ledger."""
    done = [json.loads(x) for x in open(LEDGER)] if LEDGER.exists() else []
    clash = [d for d in done if d["model"] == model_name and d["range"] == (a.range or "all")]
    if clash:
        sys.exit(f"final set already scored for {model_name} range {a.range or 'all'} ({clash[0]['when']}); not rescoring")


def _final_record(a, model_name: str):
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"model": model_name, "range": a.range or "all", "when": time.strftime("%Y-%m-%d %H:%M")}) + "\n")


def merge(a):
    """Concatenate per-sequence shards of one cache, checking they tile it without gaps or overlap."""
    parts = sorted((np.load(f, allow_pickle=False) for f in a.parts), key=lambda z: int(z["seq_range"][0]))
    edges = [tuple(int(x) for x in z["seq_range"]) for z in parts]
    if any(e[1] != nxt[0] for e, nxt in zip(edges, edges[1:])) or (a.expect and edges[-1][1] != a.expect):
        sys.exit(f"shards do not tile the cache: {edges}")
    kinds = {str(z["kl_kind"]) for z in parts}
    if len(kinds) != 1:
        sys.exit(f"shards mix KL kinds: {kinds}")
    keys = [k for k in parts[0].files if k not in ("seq_range", "kl_kind")]
    np.savez(a.out, seq_range=np.array([edges[0][0], edges[-1][1]]), kl_kind=parts[0]["kl_kind"],
             **{k: np.concatenate([z[k] for z in parts]) for k in keys})


def verify_hidden(a):
    """Recompute the reference top-k log-probs from the stored hidden states and compare with the stored ones."""
    import mlx.core as mx

    oq = _oq()
    z = np.load(Path(a.cache) / "reference.npz")
    n = min(a.n, len(z["tokens"]))
    head = _load_head(oq, Path(a.source))
    mx.eval(head)
    worst, kls = 0.0, []
    for i in range(n):
        h = _hidden_from_np(mx, z["ref_hidden"][i], str(z["ref_hidden_dtype"]))
        lg = (h @ head.T).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        got = np.array(mx.take_along_axis(lp, mx.array(z["ref_ids"][i]), axis=-1))
        worst = max(worst, float(np.abs(got - z["ref_logp"][i]).max()))
        kls.append(_full_kl_seq(mx, h, head, lg).max())  # a distribution against itself
    print(json.dumps({"sequences": n, "max_abs_logp_diff": worst, "max_self_kl": float(max(kls))}))


def score(a):
    import mlx.core as mx

    oq = _oq()
    z = np.load(Path(a.cache) / "reference.npz")
    lo, hi = (int(x) for x in a.range.split(":")) if a.range else (0, len(z["tokens"]))
    ref = {k: (z[k] if z[k].ndim == 0 else z[k][lo:hi]) for k in z.files}
    off = int(z["seq_offset"]) if "seq_offset" in z.files else 0  # one shard of sequences, resumable
    meta = json.load(open(Path(a.cache) / "meta.json")) if (Path(a.cache) / "meta.json").exists() else {}
    if meta.get("role") == "final":
        _final_guard(a, Path(a.model).name)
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

    full = a.full_kl
    if full:
        if "ref_hidden" not in ref:
            sys.exit("--full-kl needs a reference made with --save-hidden")
        if not a.source:
            sys.exit("--full-kl needs --source (the BF16 checkpoint, for its lm_head)")
        head = _load_head(oq, Path(a.source))
        mx.eval(head)
        hd = str(ref["ref_hidden_dtype"])
    cols = {k: [] for k in ("kl", "match", "nll_c", "kl_full")}
    t0 = time.time()
    for i in range(len(tokens)):
        ids = mx.array(tokens[i : i + 1])
        logits = lm(ids).logits[:, :-1]
        st = _logit_stats(mx, logits, ids[:, 1:], gather=mx.array(ref["ref_ids"][i : i + 1]))
        mx.eval(st)
        cols["kl"].append(kl.topk_kl(ref["ref_logp"][i], np.array(st["logp"][0])))
        if full:
            cols["kl_full"].append(_full_kl_seq(mx, _hidden_from_np(mx, ref["ref_hidden"][i], hd), head, logits[0]))
        cols["match"].append(np.array(st["argmax"][0]) == ref["ref_ids"][i][:, 0])
        cols["nll_c"].append(-np.array(st["tgt"][0]))
        mx.clear_cache()
    peak = mx.get_peak_memory() / 1e9

    kind = f"topk{int(ref['ref_logp'].shape[-1])}+tail"
    if full:
        gap = [t - f for f, t in zip(cols["kl_full"], cols["kl"])]  # > 0 where the bound exceeds the full KL
        bad = sum(int((g > 1e-4).sum()) for g in gap)
        worst = max(float(g.max()) for g in gap)
        print(f"positions where full KL < top-k bound by more than 1e-4: {bad} of {sum(len(g) for g in gap)}; "
              f"largest shortfall {worst:.2e}")

    def row(sel):
        r = kl.summarize(np.concatenate([cols["kl_full" if full else "kl"][i] for i in sel]),
                            np.concatenate([cols["match"][i] for i in sel]),
                            -np.concatenate([ref["ref_tgt"][i] for i in sel]),
                            np.concatenate([cols["nll_c"][i] for i in sel]))
        r["kl_kind"] = "full" if full else kind
        if full:  # the old bound over the same positions, for comparison
            t = np.concatenate([cols["kl"][i] for i in sel])
            r.update(kl_topk_kind=kind, kl_topk_mean=float(t.mean()), kl_topk_p99=float(np.percentile(t, 99)))
        return r

    rows = [{"model": model_dir.name, "category": "all", **row(range(len(tokens)))}]
    rows += [{"model": model_dir.name, "category": c, **row(np.flatnonzero(cats == c))}
             for c in sorted(set(cats))]
    if a.per_seq:  # optional: per-sequence means for paired bootstrap; cats lets a reader group them
        # `kl` is the kind named by `kl_kind` (full when --full-kl) so paired_bootstrap.py reads it unchanged.
        extra = {"kl_full": np.array([c.mean() for c in cols["kl_full"]])} if full else {}
        np.savez(a.per_seq, seq_range=np.array([off + lo, off + lo + len(tokens)]), kl=np.array([c.mean() for c in cols["kl_full" if full else "kl"]]),
                 kl_topk=np.array([c.mean() for c in cols["kl"]]), kl_kind=np.array("full" if full else kind),
                 top1=np.array([c.mean() for c in cols["match"]]), cats=cats, **extra)
    if meta.get("role") == "final":
        _final_record(a, model_dir.name)
    with open(a.out, "a") as f:
        for r in rows:
            if full:
                r.update(n_below_bound=bad, max_bound_shortfall=worst)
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
    r.add_argument("--range", default=None, help="lo:hi of the --tokens file to run, for sharded reference runs")
    r.add_argument("--tokens", default=None, help=".npz with `tokens` [N,T] and `cats` (tools.quant_kl.splits) instead of the built-in corpus")
    r.add_argument("--save-hidden", action="store_true", help="also store the bf16 hidden states before lm_head, which makes score --full-kl exact")
    r.set_defaults(fn=reference)
    s = sub.add_parser("score")
    s.add_argument("--cache", default=str(DEFAULT_CACHE))
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--ple-mode", default="mmap")
    s.add_argument("--full-kl", action="store_true", help="exact full-vocabulary KL (reference needs --save-hidden); rows say kl_kind=full")
    s.add_argument("--range", default=None, help="lo:hi sequence indices of the cache; score a shard and `merge` later")
    s.add_argument("--source", default=None, help="BF16 checkpoint dir, read for its lm_head by --full-kl")
    s.add_argument("--per-seq", default=None, help="also write per-sequence mean KL and top-1 to this .npz")
    s.set_defaults(fn=score)
    vh = sub.add_parser("verify-hidden", help="check that stored hidden states reproduce the stored top-k log-probs")
    vh.add_argument("--cache", default=str(DEFAULT_CACHE))
    vh.add_argument("--source", required=True)
    vh.add_argument("--n", type=int, default=8)
    vh.set_defaults(fn=verify_hidden)
    m = sub.add_parser("merge", help="join --per-seq shards written with --range")
    m.add_argument("parts", nargs="+")
    m.add_argument("--out", required=True)
    m.add_argument("--expect", type=int, default=None, help="total number of sequences the shards must cover")
    m.set_defaults(fn=merge)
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
