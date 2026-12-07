"""Per-layer MoE routing statistics on a seeded synthetic calibration mix.

`RouterStats` is pure numpy: feed it router logits [tokens, experts] per layer.
`run` loads a checkpoint under MLX (as tools/quant_kl does), wraps each layer's
`mlp.gate` to capture logits, and writes one JSONL row per (category, layer).
Text is generated (code/prose from workloads.generator, multilingual here),
never captured, and never written out; only counts and token totals are.

Evidence: everything recorded is Observed (what the router did on this mix).
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

COVERAGE = (0.5, 0.9, 0.99)

_MULTI = {
    "zh": "系統 緩存 視窗 模型 記憶 請求 延遲 批次 前綴 解碼 核心 串流 專家 路由 預算 訊號 樣本 結果 成本 指標".split(),
    "ja": "システム キャッシュ ウィンドウ モデル メモリ リクエスト 遅延 バッチ デコード カーネル ストリーム 予算 信号 結果 指標".split(),
    "es": "sistema memoria solicitud latencia lote prefijo decodificar núcleo flujo experto enrutador presupuesto señal muestra resultado costo".split(),
    "de": "System Speicher Anfrage Latenz Stapel Präfix Dekodierung Kern Strom Experte Router Budget Signal Stichprobe Ergebnis Kosten".split(),
    "ru": "система память запрос задержка пакет префикс декодирование ядро поток эксперт маршрутизатор бюджет сигнал выборка результат стоимость".split(),
    "fr": "système mémoire requête latence lot préfixe décodage noyau flux expert routeur budget signal échantillon résultat coût".split(),
}


def multilingual_text(seed: int, n_words: int) -> str:
    """Seeded word salad cycling through six languages, one sentence per language run."""
    r, langs, out = random.Random(seed), sorted(_MULTI), []
    while len(out) < n_words:
        words = _MULTI[r.choice(langs)]
        out += [r.choice(words) for _ in range(r.randint(6, 14))] + ["。"]
    return " ".join(out)


def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _cover(vals, fracs):
    """Smallest number of experts, taken largest first, whose sum reaches each fraction."""
    c = np.cumsum(np.sort(vals)[::-1]) / vals.sum()
    return {f"{int(f * 100)}": int(np.searchsorted(c, f - 1e-12) + 1) for f in fracs}


class RouterStats:
    """Accumulates routing statistics for one layer."""

    def __init__(self, n_experts, top_k, norm_topk_prob, coactivation=False):
        self.E, self.k, self.norm = n_experts, top_k, norm_topk_prob
        self.count = np.zeros(n_experts, np.int64)
        self.mass = np.zeros(n_experts)
        self.tail = []  # per token: last pick's share of that token's top-k weight
        self.tail_w = []  # per token: last pick's weight itself
        self.tokens = 0
        self.co = np.zeros((n_experts, n_experts), np.int64) if coactivation else None

    def update(self, logits):
        p = _softmax(np.asarray(logits, np.float64).reshape(-1, self.E))
        idx = np.argsort(-p, axis=-1, kind="stable")[:, : self.k]
        w = np.take_along_axis(p, idx, axis=-1)
        if self.norm:
            w = w / w.sum(axis=-1, keepdims=True)
        np.add.at(self.count, idx.ravel(), 1)
        np.add.at(self.mass, idx.ravel(), w.ravel())
        self.tail.append(w[:, -1] / w.sum(axis=-1))
        self.tail_w.append(w[:, -1])
        self.tokens += len(p)
        if self.co is not None:
            oh = np.zeros((len(p), self.E), np.float32)
            np.put_along_axis(oh, idx, 1, axis=-1)
            self.co += (oh.T @ oh).astype(np.int64)

    def summary(self):
        tail, tw = np.concatenate(self.tail), np.concatenate(self.tail_w)
        q = lambda a: {f"p{p}": float(np.percentile(a, p)) for p in (10, 50, 90, 99)}
        return {
            "tokens": self.tokens,
            "count": self.count.tolist(),
            "mass": self.mass.tolist(),
            "cover_count": _cover(self.count, COVERAGE),
            "cover_mass": _cover(self.mass, COVERAGE),
            "dead": int((self.count == 0).sum()),
            "min_count": int(self.count.min()),
            "max_share": float(self.count.max() / self.count.sum()),
            "tail_share_mean": float(tail.mean()),
            "tail_share": q(tail),
            "tail_weight_mean": float(tw.mean()),
            "tail_weight": q(tw),
            # last pick's total mass over all picks' total mass
            "tail_mass_fraction": float(tw.sum() / self.mass.sum()),
        }


def build_corpus(tokenizer, n_tokens, seq_len, seed):
    """[(category, token ids)] with n_tokens split evenly over code, prose, multilingual."""
    from workloads.generator import make_prompt

    n_seq = max(3, round(n_tokens / seq_len / 3)) * 3
    out = []
    for j in range(n_seq):
        cat = ("code", "prose", "multilingual")[j % 3]
        s = f"{seed}/{cat}/{j}"
        if cat == "multilingual":
            ids = tokenizer.encode(multilingual_text(hash_seed(s), seq_len))
        else:
            ids = tokenizer.encode(make_prompt(seq_len + 64, cat, seed=hash_seed(s), count_fn=lambda t: len(tokenizer.encode(t)), approx=False)[0])
        if len(ids) < seq_len:
            raise RuntimeError(f"{cat} gave {len(ids)} < {seq_len} tokens")
        out.append((cat, ids[:seq_len]))
    return out


def natural_corpus(tokenizer, n_tokens, seq_len, seed):
    """[(category, ids)]: this repository's own Python source and streamed wikitext, half each.

    Text is read at run time and only token ids are kept in memory; nothing is written."""
    from tools.quant_kl import corpus

    root = Path(__file__).resolve().parents[2]
    files = sorted(p for d in ("tools", "harness", "workloads", "evals") for p in (root / d).rglob("*.py"))
    random.Random(seed).shuffle(files)
    src = tokenizer.encode("\n\n".join(p.read_text() for p in files))
    n_seq = max(2, round(n_tokens / seq_len / 2))
    out = [("source", src[i * seq_len : (i + 1) * seq_len]) for i in range(n_seq)]
    out += [("wikitext", tokenizer.encode(t)[:seq_len]) for t in corpus._wikitext(n_seq, seed)]
    # shortcut: the public slice has about 1.3K tokens per paragraph group, so wikitext rows run
    # shorter than seq_len; stats take any length, the row's `tokens` says how many.
    if any(len(i) < seq_len for c, i in out if c == "source"):
        raise RuntimeError("repository source gave fewer than n_seq full sequences")
    return out


def hash_seed(s):
    return int.from_bytes(__import__("hashlib").sha256(s.encode()).digest()[:8], "big")


def run(a):
    from tools.optkit.adapter import require_arch

    require_arch(a.model, {"qwen4_moe"}, "expert_stats")
    import mlx.core as mx
    import mlx.nn as nn


    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.quant_kl.cli import _oq

    oq = _oq()
    model_dir = Path(a.model)
    config = json.load(open(model_dir / "config.json"))
    tc = config["text_config"]
    from mlx_lm.tokenizer_utils import load as load_tok

    tok = load_tok(model_dir, {"trust_remote_code": True})
    corpus = (natural_corpus if a.corpus == "natural" else build_corpus)(tok, a.n_tokens, a.seq_len, a.seed)

    from omlx.utils.model_loading import maybe_apply_pre_load_patches
    maybe_apply_pre_load_patches(str(model_dir), for_vlm=True)
    from mlx_vlm.utils import load_model
    from omlx.oqh import loading as oqh_loading

    oqh_loading.require_native(config)
    oqh_loading.install_load_hook()
    _, layer_cls = oq._streamed_text_args(model_dir, config)
    sys.modules[layer_cls.__module__].configure_ple_runtime(model_dir, mode=a.ple_mode)
    lm = load_model(model_dir, lazy=True, strict=False).language_model

    class Tap(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner, self.out = inner, None

        def __call__(self, x):
            self.out = self.inner(x)
            return self.out

    taps = []
    for layer in lm.model.layers:
        layer.mlp.gate = Tap(layer.mlp.gate)
        taps.append(layer.mlp.gate)
    # The flag is not in config.json; the config class defaults it, so read what the block runs with.
    blk = lm.model.layers[0].mlp
    E, k, norm = tc["num_experts"], blk.top_k, bool(blk.norm_topk_prob)
    cats = sorted({c for c, _ in corpus})
    st = {c: [RouterStats(E, k, norm) for _ in taps] for c in cats}
    st["all"] = [RouterStats(E, k, norm, coactivation=True) for _ in taps]

    t0 = time.time()
    for i, (cat, ids) in enumerate(corpus):
        lm(mx.array([ids]))
        outs = [t.out for t in taps]
        if any(o is None for o in outs):
            sys.exit("a layer's gate was not called: router bypassed by a fused path")
        mx.eval(outs)
        for li, o in enumerate(outs):
            lg = np.array(o.astype(mx.float32))
            st[cat][li].update(lg)
            st["all"][li].update(lg)
        for t in taps:
            t.out = None
        mx.clear_cache()
        if i % 4 == 0:
            print(f"seq {i + 1}/{len(corpus)} {time.time() - t0:.0f}s", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model": model_dir.name, "seed": a.seed, "seq_len": a.seq_len, "n_experts": E,
            "top_k": k, "norm_topk_prob": norm, "seconds": time.time() - t0}
    with open(out, "w") as f:
        for c in ("all", *cats):
            for li, s in enumerate(st[c]):
                f.write(json.dumps({**meta, "category": c, "layer": li, **s.summary()}) + "\n")
    np.savez_compressed(out.with_suffix(".coactivation.npz"),
                        co=np.stack([s.co for s in st["all"]]).astype(np.int32))
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(prog="expert_stats")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-tokens", type=int, default=65536)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--corpus", choices=("synthetic", "natural"), default="synthetic")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ple-mode", default="mmap")
    run(p.parse_args())


if __name__ == "__main__":
    main()
