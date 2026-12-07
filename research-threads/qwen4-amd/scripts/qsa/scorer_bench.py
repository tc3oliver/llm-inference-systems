"""QSA indexer scorer on gfx942 with an FP8 indexer cache: vLLM Triton against AITER.

Runs inside the ROCm vLLM image with the patched `amd/ops/qsa.py` overlaid (see run_bench.sh).
Both arms call the same `qsa_select_paged_tokens`; the Triton arm forces `_use_aiter_mqa` to
False, which is exactly what the unpatched gate returns for an E4M3FNUZ cache. Shapes are
Qwen4-35B-A3B's: 4 index heads, head dim 128, compress ratio 4, budget 2048 tokens (512
blocks), 1088-token attention blocks (272 compressed rows per page).

The image's vLLM C++ extensions carry gfx950 code objects only, so vLLM's
`ops.top_k_per_row_decode` cannot run on gfx942. Both arms therefore use AITER's
`top_k_per_row_decode` (same signature, gfx942 code) in its place; the substitution is
recorded in the env record and applies to both arms equally.

Writes JSON lines to /out: kind=env, kind=correctness, kind=timing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time

import torch

H, D, RATIO, TOKEN_TOPK = 4, 128, 4, 2048
BLOCK_TOPK = TOKEN_TOPK // RATIO
PAGE_TOKENS = 1088
PAGE_ROWS = PAGE_TOKENS // RATIO


def _dist_version(*names):
    from importlib.metadata import PackageNotFoundError, version

    for n in names:
        try:
            return version(n)
        except PackageNotFoundError:
            pass
    return None


def emit(f, rec):
    f.write(json.dumps(rec) + "\n")
    f.flush()
    print(json.dumps(rec), flush=True)


def make_inputs(batch, ctx, family, seed, fp8, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pages_per_req = -(-ctx // PAGE_TOKENS)
    num_pages = batch * pages_per_req + 7
    rows_total = num_pages * PAGE_ROWS
    if family == "iid":
        k = torch.randn(rows_total, D, generator=g)
        q = torch.randn(batch, H, D, generator=g)
    elif family == "structured":
        # Keys share a few directions and the query leans on one of them, so many
        # scores sit close together (near-ties) and a minority stand out.
        basis = torch.randn(8, D, generator=g)
        mix = torch.randn(rows_total, 8, generator=g).pow(3) * 0.4
        k = mix @ basis / math.sqrt(8) + 0.6 * torch.randn(rows_total, D, generator=g)
        lean = basis[torch.randint(0, 8, (batch,), generator=g)]
        q = 0.8 * lean[:, None, :] + torch.randn(batch, H, D, generator=g)
    else:
        raise ValueError(family)
    # The indexer RMS-normalises K and Q before caching/scoring.
    k = k / k.pow(2).mean(-1, keepdim=True).sqrt()
    q = q / q.pow(2).mean(-1, keepdim=True).sqrt()
    k_cache = k.view(num_pages, PAGE_ROWS, 1, D).to(device).to(fp8)
    q = q.to(device).to(fp8)
    perm = torch.randperm(num_pages, generator=g)[: batch * pages_per_req]
    page_table = perm.view(batch, pages_per_req).to(torch.int32).to(device)
    seq = torch.full((batch,), ctx, dtype=torch.int32, device=device)
    qpos = torch.full((batch,), ctx - 1, dtype=torch.int64, device=device)
    t2r = torch.arange(batch, dtype=torch.int32, device=device)
    return q, k_cache, page_table, t2r, qpos, seq


def reference_blocks(q, k_cache, page_table, ctx):
    """fp64 scores sum_h relu(q_h . k) / sqrt(D) over each request's visible blocks."""
    out_sets, kth, scores_all = [], [], []
    visible = ctx // RATIO
    for r in range(q.shape[0]):
        keys = k_cache[page_table[r].long()].reshape(-1, D)[:visible].double()
        s = torch.relu(q[r].double() @ keys.T).sum(0) / math.sqrt(D)
        top = torch.topk(s, min(BLOCK_TOPK, visible))
        out_sets.append(set(top.indices.tolist()))
        kth.append(top.values[-1].item())
        scores_all.append(s)
    return out_sets, kth, scores_all


def blocks_of(tokens_row, ctx):
    t = tokens_row[tokens_row >= 0]
    full = (ctx // RATIO) * RATIO
    t = t[t < full]
    return set((t // RATIO).unique().tolist())


def run_select(m, args_tuple, ctx, force_triton):
    q, k_cache, page_table, t2r, qpos, seq = args_tuple
    orig = m._use_aiter_mqa
    if force_triton:
        m._use_aiter_mqa = lambda *a, **k: False
    try:
        return m.qsa_select_paged_tokens(
            q, k_cache, page_table, t2r, qpos, seq, TOKEN_TOPK, RATIO,
            single_row_decode=True, max_seq_len=ctx, has_prefill=False,
        )
    finally:
        m._use_aiter_mqa = orig


def correctness(m, f, device, fp8):
    from aiter.ops.qsa import qsa_paged_mqa_logits

    for family in ("iid", "structured"):
        for ctx in (8192, 32768, 131072):
            for batch, seed in ((1, 0), (8, 1), (32, 2)):
                inp = make_inputs(batch, ctx, family, seed, fp8, device)
                q, k_cache, page_table, t2r, qpos, seq = inp
                gate = bool(m._use_aiter_mqa(q, k_cache, page_table))
                cols = -(-ctx // RATIO)
                lt, vt = m.qsa_mqa_paged(q, k_cache, page_table, t2r, qpos, seq, RATIO,
                                         num_columns=cols, single_row_decode=True)
                la, va = qsa_paged_mqa_logits(
                    q.to(torch.bfloat16), k_cache, page_table, t2r, qpos, seq, RATIO,
                    max_columns=cols, stacked_decode=True,
                    compressed_k_scale=m._unit_scale_plane(k_cache))
                vis = ctx // RATIO
                d = (lt[:, :vis] - la[:, :vis]).abs()
                scale = lt[:, :vis].abs().max().item()
                ot = run_select(m, inp, ctx, True)
                oa = run_select(m, inp, ctx, False)
                torch.cuda.synchronize()
                ref_sets, kth, ref_scores = reference_blocks(q, k_cache, page_table, ctx)
                ov_arms, ov_t, ov_a, exact_rows, boundary_only = [], [], [], 0, 0
                for r in range(batch):
                    bt, ba = blocks_of(ot[r].cpu(), ctx), blocks_of(oa[r].cpu(), ctx)
                    rs = ref_sets[r]
                    n = len(rs)
                    ov_arms.append(len(bt & ba) / n)
                    ov_t.append(len(bt & rs) / n)
                    ov_a.append(len(ba & rs) / n)
                    same = torch.equal(ot[r].sort().values, oa[r].sort().values)
                    exact_rows += int(same)
                    # Of the rows where the arms disagree: is every differing block within
                    # 1e-3 relative of the fp64 k-th score (a tie at the selection boundary)?
                    diff = (bt ^ ba)
                    s = ref_scores[r]
                    tol = 1e-3 * max(abs(kth[r]), 1e-12)
                    if not same:
                        boundary_only += int(all(abs(s[b].item() - kth[r]) <= tol for b in diff))
                emit(f, {
                    "kind": "correctness", "family": family, "ctx": ctx, "batch": batch,
                    "seed": seed, "aiter_gate_true": gate,
                    "visible_counts_equal": bool(torch.equal(vt, va)),
                    "logits_max_abs_diff": d.max().item(),
                    "logits_max_abs": scale,
                    "overlap_aiter_vs_triton_mean": statistics.mean(ov_arms),
                    "overlap_aiter_vs_triton_min": min(ov_arms),
                    "overlap_triton_vs_fp64_mean": statistics.mean(ov_t),
                    "overlap_aiter_vs_fp64_mean": statistics.mean(ov_a),
                    "rows_identical_token_sets": exact_rows,
                    "rows_disagreeing": batch - exact_rows,
                    "rows_disagreeing_only_at_boundary": boundary_only,
                    "rows": batch,
                })


def time_graph(fn, replays, inner):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    out = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(replays):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        out.append(start.elapsed_time(end) * 1000 / inner)
    return out, graph


def timing(m, f, device, fp8, rounds, replays, inner):
    for ctx in (8192, 32768, 131072):
        for batch in (1, 8, 32):
            inp = make_inputs(batch, ctx, "iid", 100 + batch, fp8, device)
            out = torch.empty(batch, TOKEN_TOPK + RATIO - 1, dtype=torch.int32, device=device)
            q, k_cache, page_table, t2r, qpos, seq = inp
            m._unit_scale_plane(k_cache)  # made eagerly, as the serving warm-up does
            orig = m._use_aiter_mqa

            def call(force):
                def fn():
                    if force:
                        m._use_aiter_mqa = lambda *a, **k: False
                    try:
                        m.qsa_select_paged_tokens(
                            q, k_cache, page_table, t2r, qpos, seq, TOKEN_TOPK, RATIO,
                            out=out, single_row_decode=True, max_seq_len=ctx)
                    finally:
                        m._use_aiter_mqa = orig
                return fn

            from aiter.ops.qsa import qsa_paged_mqa_logits

            cols = -(-ctx // RATIO)
            unit = m._unit_scale_plane(k_cache)

            def logits_triton():
                m.qsa_mqa_paged(q, k_cache, page_table, t2r, qpos, seq, RATIO,
                                num_columns=cols, single_row_decode=True)

            def logits_aiter():
                qsa_paged_mqa_logits(q.to(torch.bfloat16), k_cache, page_table, t2r, qpos,
                                     seq, RATIO, max_columns=cols, stacked_decode=True,
                                     compressed_k_scale=unit)

            arms = {"triton": call(True), "aiter": call(False),
                    "triton_logits": logits_triton, "aiter_logits": logits_aiter}
            graphs = {a: time_graph(fn, 1, inner)[1] for a, fn in arms.items()}
            samples = {a: [] for a in arms}
            names = list(arms)
            # Rotate the arm order every round within one session: matched in time.
            for rnd in range(rounds):
                order = names[rnd % len(names):] + names[:rnd % len(names)]
                for arm in order:
                    g = graphs[arm]
                    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    for _ in range(replays):
                        st.record()
                        g.replay()
                        en.record()
                        en.synchronize()
                        samples[arm].append(st.elapsed_time(en) * 1000 / inner)
            for op, pair in (("qsa_select_paged_tokens(score+topk+expand)", ("triton", "aiter")),
                             ("logits_only", ("triton_logits", "aiter_logits"))):
                rec = {"kind": "timing", "op": op, "ctx": ctx, "batch": batch, "rows": batch,
                       "graph": True, "inner_calls_per_replay": inner,
                       "samples_per_arm": len(samples[pair[0]])}
                for arm, key in zip(pair, ("triton", "aiter")):
                    v = sorted(samples[arm])
                    rec[f"{key}_us_median"] = statistics.median(v)
                    rec[f"{key}_us_p10"] = v[len(v) // 10]
                    rec[f"{key}_us_p90"] = v[(9 * len(v)) // 10]
                rec["speedup_median"] = rec["triton_us_median"] / rec["aiter_us_median"]
                emit(f, rec)
            del graphs
            torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/out/scorer.jsonl")
    p.add_argument("--skip-correctness", action="store_true")
    p.add_argument("--skip-timing", action="store_true")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--replays", type=int, default=20)
    p.add_argument("--inner", type=int, default=10)
    p.add_argument("--native-topk", action="store_true",
                   help="keep vLLM's C++ top_k_per_row_decode (needs gfx942 extensions)")
    a = p.parse_args()
    import aiter
    import vllm
    from vllm.platforms import current_platform
    import vllm.models.qwen4_exp.amd.ops.qsa as m
    import vllm._custom_ops as vops
    from aiter.ops.topk import top_k_per_row_decode as aiter_topk

    if not a.native_topk:
        vops.top_k_per_row_decode = aiter_topk  # see module docstring

    device = torch.device("cuda", 0)
    fp8 = current_platform.fp8_dtype()
    props = torch.cuda.get_device_properties(0)
    bus = getattr(props, "pci_bus_id", None)
    with open(a.out, "a") as f:
        emit(f, {"kind": "env", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "device_count": torch.cuda.device_count(), "arch": props.gcnArchName,
                 "name": props.name, "cus": props.multi_processor_count,
                 "pci_bus_id": bus, "expect_bdf": os.environ.get("EXPECT_BDF"),
                 "fp8_dtype": str(fp8), "vllm": vllm.__version__,
                 "aiter": _dist_version("amd-aiter", "aiter"),
                 "torch": torch.__version__,
                 "topk_substitute": None if a.native_topk
                 else "aiter.ops.topk.top_k_per_row_decode (both arms)",
                 "image_id": os.environ.get("IMAGE_ID"),
                 "gate_line_patched": "current_platform.fp8_dtype()" in open(m.__file__).read()})
        assert torch.cuda.device_count() == 1
        if not a.skip_correctness:
            correctness(m, f, device, fp8)
        if not a.skip_timing:
            timing(m, f, device, fp8, a.rounds, a.replays, a.inner)


if __name__ == "__main__":
    main()
