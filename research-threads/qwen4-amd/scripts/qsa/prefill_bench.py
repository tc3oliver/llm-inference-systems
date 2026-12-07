"""QSA sparse prefill attention on gfx942: vLLM Triton (paged) against AITER FlyDSL.

vLLM's arm is `qsa_sparse_paged_attention`, the op that serves QSA prefill rows on gfx942
today. AITER's arm is `aiter.ops.qsa.qsa_sparse_prefill` (FlyDSL, gfx942 only), which no
vLLM path calls. AITER requires contiguous BF16 K and V of shape [tokens, kv_heads, 256];
vLLM's cache interleaves K and V in the last dimension of each token, so its K and V are
strided views that AITER cannot read in place. Two AITER timings are therefore taken:
`aiter_kernel` on K/V already packed, and `aiter_gather` that first copies the request's
context K and V out of the paged cache (the cost a wiring without an AITER change pays).

Shapes are Qwen4-35B-A3B's attention: 16 Q heads, 2 KV heads, head dim 256, softmax scale
256**-0.5, token budget 2048 (512 four-token blocks, index width 2051), 1088-token pages.
The selection is synthetic: per row, all complete blocks if there are at most 512,
otherwise 512 distinct blocks spread over the causal window, then the open group's tail.

Writes JSON lines to /out: kind=env, kind=correctness, kind=timing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

HQ, HK, D, RATIO, TOPK = 16, 2, 256, 4, 512
WIDTH = 4 * TOPK + 3
PAGE = 1088
SCALE = D**-0.5
STRIDE_PRIME = 40009  # coprime with every block count below 40009


def emit(f, rec):
    f.write(json.dumps(rec) + "\n")
    f.flush()
    print(json.dumps(rec), flush=True)


def build_indices(rows, prefix, device, seed):
    """Request-local token ids in the layout both kernels accept."""
    pos = torch.arange(prefix, prefix + rows, device=device, dtype=torch.int64)
    v = pos + 1
    nblk = v // RATIO
    count = torch.clamp(nblk, max=TOPK)
    g = torch.Generator(device=device).manual_seed(seed)
    offset = torch.randint(0, 2**30, (rows,), device=device, generator=g)
    k = torch.arange(TOPK, device=device, dtype=torch.int64)
    safe = torch.clamp(nblk, min=1)
    blocks = (offset[:, None] + k[None, :] * STRIDE_PRIME) % safe[:, None]
    tok = blocks[:, :, None] * RATIO + torch.arange(RATIO, device=device)[None, None, :]
    tok = tok.reshape(rows, 4 * TOPK)
    col = torch.arange(4 * TOPK, device=device)[None, :]
    tok = torch.where(col < 4 * count[:, None], tok, torch.full_like(tok, -1))
    out = torch.full((rows, WIDTH), -1, dtype=torch.int64, device=device)
    out[:, : 4 * TOPK] = tok
    # Tail: tokens 4*nblk .. v-1, written right after the expanded blocks.
    tail_n = v - 4 * nblk
    for t in range(RATIO - 1):
        has = tail_n > t
        c = 4 * count + t
        r = torch.nonzero(has).squeeze(1)
        out[r, c[r]] = (4 * nblk + t)[r]
    return out.to(torch.int32).contiguous()


def make_case(ctx, rows, device, seed):
    prefix = ctx - rows
    g = torch.Generator(device="cpu").manual_seed(seed)
    pages = -(-ctx // PAGE)
    num_blocks = pages + 5
    # Per-layer cache in the BLNHC layout: [blocks, tokens, kv_heads, K|V].
    kv = torch.randn(num_blocks, PAGE, HK, 2 * D, generator=g).to(torch.bfloat16).to(device)
    k_cache, v_cache = kv[..., :D], kv[..., D:]
    perm = torch.randperm(num_blocks, generator=g)[:pages]
    block_table = perm.view(1, pages).to(torch.int32).to(device)
    q = torch.randn(rows, HQ, D, generator=g).to(torch.bfloat16).to(device)
    idx = build_indices(rows, prefix, device, seed)
    t2r = torch.zeros(rows, dtype=torch.int32, device=device)
    local = torch.arange(ctx, device=device)
    slots = (block_table[0].long()[local // PAGE] * PAGE + local % PAGE)
    return dict(q=q, k_cache=k_cache, v_cache=v_cache, block_table=block_table, idx=idx,
                t2r=t2r, slots=slots, prefix=prefix, rows=rows, ctx=ctx)


def gather_kv(c):
    kf, vf = c["k_cache"].flatten(0, 1), c["v_cache"].flatten(0, 1)
    return kf.index_select(0, c["slots"]), vf.index_select(0, c["slots"])


def reference(c, sample_rows, kp, vp):
    out = []
    for r in sample_rows:
        sel = c["idx"][r]
        sel = sel[sel >= 0].long()
        k = kp[sel].float()  # [n, HK, D]
        v = vp[sel].float()
        q = c["q"][r].float().view(HK, HQ // HK, D)
        s = torch.einsum("hgd,nhd->hgn", q, k) * SCALE
        p = torch.softmax(s, dim=-1)
        out.append(torch.einsum("hgn,nhd->hgd", p, v).reshape(HQ, D))
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out/prefill.jsonl")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--ctx", type=int, nargs="+", default=[8192, 32768, 131072])
    ap.add_argument("--modes", nargs="+", default=["chunk2048", "full"])
    ap.add_argument("--pool", action="store_true",
                    help="add arm aiter_pool: K/V read in place from the paged cache through "
                         "qsa_paged_kv_pool/kv_slots (needs an AITER with strided K/V rows)")
    ap.add_argument("--no-triton", action="store_true", help="drop the triton arm")
    ap.add_argument("--tag", default=None, help="free-form label copied into every record")
    a = ap.parse_args()
    import vllm
    import vllm.models.qwen4_exp.amd.ops.qsa as m
    from aiter.ops.qsa import qsa_sparse_prefill

    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(0)
    with open(a.out, "a") as f:
        import importlib.metadata as md
        import os
        emit(f, {"kind": "env", "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": a.tag,
                 "aiter_qsa_platform": os.environ.get("AITER_QSA_PLATFORM"),
                 "flydsl": md.version("flydsl"), "aiter": md.version("amd-aiter"),
                 "device_count": torch.cuda.device_count(), "arch": props.gcnArchName,
                 "name": props.name, "vllm": vllm.__version__, "torch": torch.__version__})
        assert torch.cuda.device_count() == 1
        for ctx in a.ctx:
            for mode in a.modes:
                rows = min(ctx, int(mode.removeprefix("chunk"))) if mode.startswith("chunk") else ctx
                c = make_case(ctx, rows, device, seed=ctx + rows)
                kp, vp = gather_kv(c)
                ql, pl = (rows,), (c["prefix"],)
                out_t = torch.empty_like(c["q"])
                out_a = torch.empty_like(c["q"])

                def triton():
                    m.qsa_sparse_paged_attention(c["q"], c["k_cache"], c["v_cache"], c["idx"],
                                                 c["block_table"], c["t2r"], out_t)

                def aiter_kernel():
                    qsa_sparse_prefill(c["q"], kp, vp, c["idx"], query_lens=ql,
                                       prefix_lens=pl, softmax_scale=SCALE, out=out_a)

                def aiter_gather():
                    k2, v2 = gather_kv(c)
                    qsa_sparse_prefill(c["q"], k2, v2, c["idx"], query_lens=ql,
                                       prefix_lens=pl, softmax_scale=SCALE, out=out_a)

                def gather_only():
                    gather_kv(c)

                arms = {"triton": triton, "aiter_kernel": aiter_kernel,
                        "aiter_gather": aiter_gather, "gather_only": gather_only}
                if a.pool:
                    from aiter.ops.qsa import qsa_paged_kv_pool, qsa_paged_kv_slots
                    # vLLM's cache keeps K|V per head, so with 2 KV heads the head vectors
                    # of a token are not dense and AITER's pool view refuses the cache; each
                    # KV head alone is a valid pool, so the op runs once per KV head.
                    G = HQ // HK
                    pools = [qsa_paged_kv_pool(c["k_cache"][:, :, h:h + 1], c["v_cache"][:, :, h:h + 1])
                             for h in range(HK)]
                    assert all(p_ is not None for p_ in pools)
                    pool = pools[0]
                    kv_slots = qsa_paged_kv_slots(ql, pl, c["block_table"], pool.page_size,
                                                  pool.rows_per_page)
                    out_p = torch.empty_like(c["q"])
                    out_h = torch.empty(rows, G, D, dtype=c["q"].dtype, device=device)

                    def aiter_pool():
                        for h, p_ in enumerate(pools):
                            qsa_sparse_prefill(c["q"][:, h * G:(h + 1) * G].contiguous(), p_.k,
                                               p_.v, c["idx"], query_lens=ql, prefix_lens=pl,
                                               softmax_scale=SCALE, out=out_h, kv_slots=kv_slots)
                            out_p[:, h * G:(h + 1) * G].copy_(out_h)

                    def slots_only():
                        qsa_paged_kv_slots(ql, pl, c["block_table"], pool.page_size,
                                           pool.rows_per_page)

                    # Control for the per-head split itself: packed contiguous K/V of one KV
                    # head per call, no strides, no slot table.
                    kp_h = [kp[:, h:h + 1].contiguous() for h in range(HK)]
                    vp_h = [vp[:, h:h + 1].contiguous() for h in range(HK)]
                    out_k = torch.empty_like(c["q"])

                    def aiter_kernel_perhead():
                        for h in range(HK):
                            qsa_sparse_prefill(c["q"][:, h * G:(h + 1) * G].contiguous(),
                                               kp_h[h], vp_h[h], c["idx"], query_lens=ql,
                                               prefix_lens=pl, softmax_scale=SCALE, out=out_h)
                            out_k[:, h * G:(h + 1) * G].copy_(out_h)

                    arms["aiter_pool"] = aiter_pool
                    arms["aiter_kernel_perhead"] = aiter_kernel_perhead
                    arms["slots_only"] = slots_only
                if a.no_triton:
                    arms.pop("triton")
                for fn in arms.values():  # compile and warm every arm
                    fn()
                    fn()
                torch.cuda.synchronize()

                # Correctness on a sample of rows (first, last, spread), fp32 reference.
                if not a.no_triton:
                    triton()
                else:
                    out_t.zero_()
                aiter_kernel()
                if a.pool:
                    aiter_pool()
                    aiter_kernel_perhead()
                torch.cuda.synchronize()
                g = torch.Generator().manual_seed(7)
                sample = sorted({0, rows - 1, *torch.randint(0, rows, (62,), generator=g).tolist()})
                ref = reference(c, sample, kp, vp)
                st_ = out_t[sample].float()
                sa = out_a[sample].float()
                emit(f, {"kind": "correctness", "ctx": ctx, "mode": mode, "rows": rows,
                         "prefix": c["prefix"], "rows_checked": len(sample),
                         "triton_vs_ref_max_abs": (st_ - ref).abs().max().item(),
                         "aiter_vs_ref_max_abs": (sa - ref).abs().max().item(),
                         "aiter_vs_triton_max_abs": (sa - st_).abs().max().item(),
                         "aiter_vs_triton_full_max_abs": (out_a.float() - out_t.float()).abs().max().item(),
                         "ref_max_abs": ref.abs().max().item(),
                         "aiter_finite": bool(torch.isfinite(out_a).all().item()),
                         "triton_finite": bool(torch.isfinite(out_t).all().item()),
                         "tag": a.tag, "triton_ran": not a.no_triton,
                         **({"pool_vs_kernel_full_max_abs": (out_p.float() - out_a.float()).abs().max().item(),
                             "pool_vs_ref_max_abs": (out_p[sample].float() - ref).abs().max().item(),
                             "pool_bitwise_equal_kernel": bool(torch.equal(out_p, out_a)),
                             "perhead_bitwise_equal_kernel": bool(torch.equal(out_k, out_a))}
                            if a.pool else {})})

                samples = {k: [] for k in arms}
                names = list(arms)
                for rnd in range(a.rounds):
                    order = names[rnd % len(names):] + names[:rnd % len(names)]
                    for arm in order:
                        fn = arms[arm]
                        for _ in range(a.iters):
                            torch.cuda.synchronize()
                            st, en = (torch.cuda.Event(enable_timing=True),
                                      torch.cuda.Event(enable_timing=True))
                            st.record()
                            fn()
                            en.record()
                            en.synchronize()
                            samples[arm].append(st.elapsed_time(en) * 1000)
                rec = {"kind": "timing", "ctx": ctx, "mode": mode, "rows": rows,
                       "prefix": c["prefix"], "graph": False, "tag": a.tag,
                       "samples_per_arm": len(samples["aiter_kernel"])}
                for arm, v in samples.items():
                    v = sorted(v)
                    rec[f"{arm}_us_median"] = statistics.median(v)
                    rec[f"{arm}_us_p10"] = v[len(v) // 10]
                    rec[f"{arm}_us_p90"] = v[(9 * len(v)) // 10]
                if not a.no_triton:
                    rec["speedup_kernel_median"] = rec["triton_us_median"] / rec["aiter_kernel_us_median"]
                    rec["speedup_with_gather_median"] = rec["triton_us_median"] / rec["aiter_gather_us_median"]
                emit(f, rec)
                del c, kp, vp, out_t, out_a
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
