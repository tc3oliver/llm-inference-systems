"""KL math on top-k reference distributions. Pure numpy, no model needed.

Approximation. The reference stores, per position, its top-k log-probs and the
log-normalizer. KL(P||Q) is evaluated on the coarsened support {top-k ids} plus
one "tail" bucket holding the remaining mass of each distribution:

    KL_k = sum_{i in topk} p_i log(p_i/q_i) + p_tail log(p_tail/q_tail)

q_i is the candidate's exact probability at the reference's top-k ids (full
softmax), q_tail = 1 - sum q_i. By the data-processing inequality KL_k <= KL,
so scores are a lower bound; they miss divergence inside the tail. Tail masses
come from float32 log-probs and are floored at TAIL_FLOOR.
"""

import numpy as np

TAIL_FLOOR = 1e-9


def tail_logmass(topk_logp: np.ndarray) -> np.ndarray:
    """log(1 - sum exp(topk_logp)) along the last axis, floored."""
    lp = topk_logp.astype(np.float64)
    m = lp.max(axis=-1, keepdims=True)
    lse = (m + np.log(np.exp(lp - m).sum(axis=-1, keepdims=True)))[..., 0]
    tail = np.maximum(-np.expm1(lse), TAIL_FLOOR)
    return np.log(tail)


def topk_kl(ref_logp: np.ndarray, cand_logp: np.ndarray) -> np.ndarray:
    """Per-position KL_k(ref || cand); both [..., k] log-probs on the ref's top-k ids."""
    p = ref_logp.astype(np.float64)
    q = cand_logp.astype(np.float64)
    lt_p, lt_q = tail_logmass(p), tail_logmass(q)
    head = (np.exp(p) * (p - q)).sum(axis=-1)
    tail = np.exp(lt_p) * (lt_p - lt_q)
    # float noise can push a true ~0 slightly negative; real KL_k >= 0.
    return np.maximum(head + tail, 0.0)


def full_kl(ref_logp: np.ndarray, cand_logp: np.ndarray) -> np.ndarray:
    """Exact per-position KL(ref || cand); both [..., V] log-probs over the whole vocabulary."""
    p = ref_logp.astype(np.float64)
    return np.maximum((np.exp(p) * (p - cand_logp.astype(np.float64))).sum(axis=-1), 0.0)


def summarize(kl, top1_match, nll_ref, nll_cand) -> dict:
    """Aggregate flat per-position arrays into the reported scores."""
    kl = np.asarray(kl, dtype=np.float64)
    return {
        "n_tokens": int(kl.size),
        "kl_mean": float(kl.mean()),
        "kl_p50": float(np.percentile(kl, 50)),
        "kl_p99": float(np.percentile(kl, 99)),
        "top1_agreement": float(np.mean(top1_match)),
        "ppl_ref": float(np.exp(np.mean(nll_ref))),
        "ppl_cand": float(np.exp(np.mean(nll_cand))),
    }
