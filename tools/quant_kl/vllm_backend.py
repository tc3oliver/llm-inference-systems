"""vLLM backend for quant_kl: same reference.npz format, no MLX.

reference: run a checkpoint with prompt_logprobs=k. vLLM returns normalized
log-probs (log-softmax over the full vocabulary), so the stored "lse" is 0 and
the tail mass is 1 - sum(exp(topk)), exactly what kl.topk_kl computes.

score: run another configuration on the same tokens with prompt_logprob_token_ids
set to the reference top-k ids of every position, so the candidate's log-prob at
those ids is exact, not a top-n approximation. Top-1 agreement needs the
candidate's own argmax, taken from prompt_logprobs=1 in the same request.

The reference here is whatever checkpoint the engine loads. For a FP8-only
host that is FP8, so KL is against FP8, not against BF16.
"""

import json
import os
import time
from pathlib import Path

import numpy as np

from . import corpus, kl

DEFAULT_CACHE = Path(os.environ.get("QUANT_KL_CACHE", "~/.cache/quant-kl")).expanduser()


def parse_topk(plp, tokens, k):
    """Prompt logprobs of one sequence -> (ids[T-1,k] int32, logp[T-1,k] f32, tgt[T-1] f32).

    plp[0] is None (no context for the first token). plp[i] maps token id ->
    object with .logprob and .rank; vLLM adds the actual next token to the dict
    even when it ranks below k, so only rank <= k entries form the top-k.
    """
    if len(plp) != len(tokens) or plp[0] is not None:
        raise ValueError("prompt_logprobs must have one entry per token with None first")
    ids = np.empty((len(tokens) - 1, k), np.int32)
    logp = np.empty((len(tokens) - 1, k), np.float32)
    tgt = np.empty(len(tokens) - 1, np.float32)
    for i, d in enumerate(plp[1:]):
        top = sorted((v.rank, t, v.logprob) for t, v in d.items() if v.rank <= k)
        if len(top) != k or [r for r, _, _ in top] != list(range(1, k + 1)):
            raise ValueError(f"position {i}: expected ranks 1..{k}, got {[r for r, _, _ in top]}")
        ids[i] = [t for _, t, _ in top]
        logp[i] = [lp for _, _, lp in top]
        tgt[i] = d[int(tokens[i + 1])].logprob
    return ids, logp, tgt


def parse_scored(plp, id_logprobs, tokens):
    """One scoring request -> (logp[T-1,k], argmax[T-1], tgt[T-1]).

    The request carried prompt_logprobs=1 (gives argmax and the target token's
    log-prob) and prompt_logprob_token_ids=ref_ids; vLLM returns the log-probs
    at those ids as the ndarray RequestOutput.prompt_token_id_logprobs
    [T-1, k], rows aligned with ref_ids. -inf marks padding (-1 ids), which
    the caller never sends, so any non-finite value is an error.
    """
    logp = np.asarray(id_logprobs, np.float32)
    if logp.ndim != 2 or logp.shape[0] != len(tokens) - 1 or len(plp) != len(tokens):
        raise ValueError(f"shape mismatch: id_logprobs {logp.shape}, {len(tokens)} tokens, {len(plp)} plp rows")
    if not np.isfinite(logp).all():
        raise ValueError("non-finite log-prob at a requested id")
    argmax = np.empty(len(tokens) - 1, np.int32)
    tgt = np.empty(len(tokens) - 1, np.float32)
    for i, d in enumerate(plp[1:]):
        argmax[i] = next(t for t, v in d.items() if v.rank == 1)
        tgt[i] = d[int(tokens[i + 1])].logprob
    return logp, argmax, tgt


def tokenize(model, n_seq, seq_len, seed, wiki_split="test", wiki_pages=3):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    toks, cats = [], []
    for cat, text in corpus.build_texts(n_seq, seed, wiki_split=wiki_split, wiki_pages=wiki_pages):
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) < seq_len:
            raise RuntimeError(f"{cat} text gave {len(ids)} < {seq_len} tokens; lower --seq-len")
        toks.append(ids[:seq_len])
        cats.append(cat)
    return np.array(toks, dtype=np.int32), np.array(cats)


def _engine(a, max_logprobs):
    from vllm import LLM

    return LLM(a.model, trust_remote_code=True, max_model_len=a.seq_len + 16, max_logprobs=max_logprobs,
               max_num_seqs=a.max_num_seqs, enforce_eager=a.enforce_eager,
               enable_prefix_caching=False, gpu_memory_utilization=a.gpu_mem)


def _generate(llm, prompts, **sp):
    from vllm import SamplingParams

    outs = llm.generate([{"prompt_token_ids": [int(t) for t in p]} for p in prompts],
                        SamplingParams(max_tokens=1, temperature=0.0, **sp), use_tqdm=False)
    return [o.prompt_logprobs for o in outs]


def reference(a):
    t0 = time.time()
    tokens, cats = tokenize(a.model, a.n_seq, a.seq_len, a.seed, a.wiki_split, a.wiki_pages)
    llm = _engine(a, a.k)
    plps = _generate(llm, tokens, prompt_logprobs=a.k)
    parsed = [parse_topk(p, t, a.k) for p, t in zip(plps, tokens)]
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    ids, logp, tgt = (np.stack(x) for x in zip(*parsed))
    np.savez(dest / "reference.npz", tokens=tokens, cats=cats, ref_ids=ids, ref_logp=logp,
             ref_lse=np.zeros(tgt.shape, np.float32), ref_tgt=tgt)
    meta = {"backend": "vllm", "model": Path(a.model).name, "seed": a.seed, "n_seq": a.n_seq,
            "seq_len": a.seq_len, "k": a.k, "wiki_split": a.wiki_split, "max_num_seqs": a.max_num_seqs,
            "enforce_eager": a.enforce_eager, "seconds": time.time() - t0}
    (dest / "meta.json").write_text(json.dumps(meta))
    print(f"done {time.time() - t0:.0f}s")


def score(a):
    t0 = time.time()
    ref = np.load(Path(a.cache) / "reference.npz")
    tokens, cats, ref_ids = ref["tokens"], ref["cats"], ref["ref_ids"]
    from vllm import SamplingParams

    llm = _engine(a, ref_ids.shape[-1])
    kls, match, nll_c = [], [], []
    for i in range(0, len(tokens), a.chunk):
        sl = range(i, min(i + a.chunk, len(tokens)))
        outs = llm.generate([{"prompt_token_ids": [int(t) for t in tokens[j]]} for j in sl],
                            [SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1,
                                            prompt_logprob_token_ids=ref_ids[j].tolist()) for j in sl],
                            use_tqdm=False)
        for j, o in zip(sl, outs):
            logp, argmax, tgt = parse_scored(o.prompt_logprobs, o.prompt_token_id_logprobs, tokens[j])
            kls.append(kl.topk_kl(ref["ref_logp"][j], logp))
            match.append(argmax == ref_ids[j][:, 0])
            nll_c.append(-tgt)

    def row(sel):
        return kl.summarize(np.concatenate([kls[i] for i in sel]), np.concatenate([match[i] for i in sel]),
                            -np.concatenate([ref["ref_tgt"][i] for i in sel]),
                            np.concatenate([nll_c[i] for i in sel]))

    label = a.label or Path(a.model).name
    cfg = {"max_num_seqs": a.max_num_seqs, "enforce_eager": a.enforce_eager, "chunk": a.chunk}
    rows = [{"model": label, "category": "all", **row(range(len(tokens)))}]
    rows += [{"model": label, "category": c, **row(np.flatnonzero(cats == c))} for c in sorted(set(cats))]
    with open(a.out_file, "a") as f:
        for r in rows:
            r.update(k=int(ref_ids.shape[-1]), backend="vllm", **cfg, seconds=time.time() - t0)
            f.write(json.dumps(r) + "\n")
            print(r["category"], f"KL {r['kl_mean']:.6f} p99 {r['kl_p99']:.5f} top1 {r['top1_agreement']:.5f}")
