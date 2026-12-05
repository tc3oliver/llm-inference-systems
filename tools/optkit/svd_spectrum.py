"""Weight-space SVD spectra of the BF16 reference against round-to-nearest quantization, CPU only.

    python -m tools.optkit.svd_spectrum --source DIR --out JSONL

Per tensor: energy retained vs rank (from the eigenvalues of the smaller Gram matrix, so no
full SVD), the relative squared error of min/max affine quantization at 8, 4, 3 and 2 bits,
and for each the smallest rank whose truncation error is no larger, with the stored bytes of
that rank's two factors quantized at FACTOR_BITS against the tensor's own quantized bytes.
Weight-space only: no activation statistics, so this is the unwhitened spectrum. The factors'
own quantization error is not added, which favours low rank. Evidence: Observed.
"""

import argparse
import json
import re

import numpy as np

from tools.optkit.expert_similarity import Shards, bf16_to_f32

BITS = (8, 4, 3, 2)
FACTOR_BITS = 4
GROUP = 64


def gram_chunked(w, chunk=16384):
    """Gram of the smaller side of a [m, n] matrix (accumulated in float64), as an [k, k] array."""
    m, n = w.shape
    if m >= n:
        g = np.zeros((n, n))
        for lo in range(0, m, chunk):
            x = bf16_to_f32(w[lo : lo + chunk]).astype(np.float64)
            g += x.T @ x
        return g
    x = bf16_to_f32(w).astype(np.float64)
    return x @ x.T


def spectrum_sq(g):
    """Descending squared singular values from a Gram matrix."""
    return np.clip(np.linalg.eigvalsh(g)[::-1], 0, None)


def rtn_error(w, bits, group, chunk=16384):
    """Relative squared error of per-group min/max affine quantization along the last axis."""
    err = tot = 0.0
    for lo in range(0, w.shape[0], chunk):
        x = bf16_to_f32(w[lo : lo + chunk]).astype(np.float64)
        g = x.reshape(x.shape[0], -1, group)
        mn, mx = g.min(-1, keepdims=True), g.max(-1, keepdims=True)
        scale = np.where(mx > mn, (mx - mn) / (2**bits - 1), 1.0)
        q = np.clip(np.rint((g - mn) / scale), 0, 2**bits - 1) * scale + mn
        err += float(((g - q) ** 2).sum())
        tot += float((g**2).sum())
    return err / tot


def quant_bytes(m, n, bits, group):
    return m * n * bits / 8 + m * n / group * 4  # fp16 scale and bias per group


def rank_for_error(s2, e):
    """Smallest rank r with 1 - energy(r) <= e (full rank if never)."""
    resid = 1 - np.cumsum(s2) / s2.sum()
    hit = np.nonzero(resid <= e)[0]
    return int(hit[0]) + 1 if len(hit) else len(s2)


def factor_bytes(m, n, r, bits, group):
    """Two factors [m, r] and [r, n] stored quantized; groups run along r (shortened if r < group)."""
    g = min(group, r)
    return quant_bytes(m, r, bits, g) + quant_bytes(r, n, bits, g)


def tensor_row(name, family, w, group=GROUP):
    m, n = w.shape
    s2 = spectrum_sq(gram_chunked(w))
    row = {"name": name, "family": family, "shape": [m, n], "full_rank": len(s2),
           "stable_rank": float(s2.sum() / s2[0]),
           "rank_for_energy": {str(1 - e): rank_for_error(s2, e) for e in (0.1, 0.01, 0.001)}}
    for b in BITS:
        e = rtn_error(w, b, group)
        r = rank_for_error(s2, e)
        row[f"q{b}"] = {"rel_err": e, "bytes": quant_bytes(m, n, b, group), "rank_equal_error": r,
                        "factor_bytes": factor_bytes(m, n, r, FACTOR_BITS, group),
                        "factor_vs_quant": factor_bytes(m, n, r, FACTOR_BITS, group) / quant_bytes(m, n, b, group)}
    return row


def select(src, ple_shards=(0, 1, 2, 3), ple_layers=(1,)):
    L = r"model\.language_model\.layers\.(\d+)\."
    fams = [("gdn_in_qkv", L + r"linear_attn\.in_proj_qkv\.weight$"), ("gdn_in_z", L + r"linear_attn\.in_proj_z\.weight$"),
            ("gdn_out", L + r"linear_attn\.out_proj\.weight$"), ("attn_q", L + r"self_attn\.q_proj\.weight$"),
            ("attn_k", L + r"self_attn\.k_proj\.weight$"), ("attn_v", L + r"self_attn\.v_proj\.weight$"),
            ("attn_o", L + r"self_attn\.o_proj\.weight$"), ("lm_head", r"lm_head\.weight$")]
    for fam, pat in fams:
        for k in sorted(src.map, key=lambda k: (len(k), k)):
            if re.match(pat, k):
                yield fam, k, 64
    for li in ple_layers:
        for s in ple_shards:
            yield "ple_table", f"model.language_model.layers.{li}.ple.ple_embedding.ngram_embedding.shard_{s}.weight", 32


def main():
    p = argparse.ArgumentParser(prog="svd_spectrum")
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    src = Shards(a.source)
    with open(a.out, "w") as f:
        for fam, name, group in select(src):
            row = tensor_row(name, fam, src.get(name), group)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(name, row["shape"], f"q3 err {row['q3']['rel_err']:.4f} rank {row['q3']['rank_equal_error']}/{row['full_rank']} "
                  f"factor/quant {row['q3']['factor_vs_quant']:.2f}", flush=True)


if __name__ == "__main__":
    main()
