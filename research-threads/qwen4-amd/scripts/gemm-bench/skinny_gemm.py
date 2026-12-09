"""Skinny-M GEMM microbench for the Qwen4 trunk shapes on one GPU (gfx942), inside the vLLM image.

Every scheme computes out[M, N] = x[M, K] @ W[N, K].T in BF16 out, activation quantization included
where the scheme needs it. Timing: one HIP graph per (shape, M, scheme) that calls the op once on each
of R weight copies (R copies span >= 2 GiB, so the 256 MiB MALL cannot hold them, as in real decode
where the other ~4 GB of weights stream between two calls of one layer). Replayed `reps` times; the
time per call is total / (R * reps). The weights are random; the error column only checks layout.

Schemes (names as in the output):
  bf16_vllm        vLLM's ROCm unquantized dispatch (wvSplitK skinny kernel for M <= 5, else F.linear)
  bf16_torch       torch F.linear (hipBLASLt)
  block_triton     per_token_group_quant_fp8 (1x128) + w8a8_triton_block_scaled_mm   [vLLM, AITER off]
  block_aiter      aiter per_1x128 quant + aiter.gemm_a8w8_blockscale (CK)           [vLLM, AITER on, gfx942]
  ptpc_scaled_mm   per-token dynamic quant + torch._scaled_mm rowwise (hipBLASLt)    [PTPC]
  ptpc_aiter_ck    per-token dynamic quant + aiter.gemm_a8w8_CK                      [PTPC, AITER]
  pt_wvsplitkq     static per-tensor quant + vLLM wvSplitKQ skinny FP8 (M <= 4 only)  [reference: needs a calibrated static scale]
  *_nq            (incl. pt_wvsplitkq_nq) the same GEMM on an activation quantized once outside the graph (GEMM time alone)
  quant_group / quant_token   the activation quant step alone
Weight-only FP8 (BF16 activations) has no gfx942 kernel in this image: aiter.gemm_a16w8_asm is gfx950-only.
"""

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F

SHAPES = [  # name, N, K, calls per decode token (vLLM fused modules)
    ("gdn_in_qkvz", 12288, 2048, 30),
    ("gdn_out", 2048, 4096, 30),
    ("qsa_qkv", 9216, 2048, 10),
    ("qsa_o", 2048, 4096, 10),
    ("indexer_qk", 640, 2048, 10),
    ("shexp_gate_up", 1024, 2048, 40),
    ("shexp_down", 2048, 512, 40),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ms", default="1,2,4,8,16,32")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--span-gib", type=float, default=2.0)
    p.add_argument("--schemes", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    from vllm.platforms import current_platform
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8, w8a8_triton_block_scaled_mm)
    import aiter
    from aiter import QuantType, get_hip_quant

    dev = torch.device("cuda", 0)
    fp8 = current_platform.fp8_dtype()
    fmax = torch.finfo(fp8).max
    cu = torch.cuda.get_device_properties(0).multi_processor_count
    q1x128 = get_hip_quant(QuantType.per_1x128)
    qtok = get_hip_quant(QuantType.per_Token)
    meta = {"device": torch.cuda.get_device_name(0), "arch": torch.cuda.get_device_properties(0).gcnArchName,
            "pci_bus_id": torch.cuda.get_device_properties(0).pci_bus_id, "device_count": torch.cuda.device_count(),
            "fp8_dtype": str(fp8), "cu": cu, "torch": torch.__version__, "reps": a.reps, "span_gib": a.span_gib}
    print("META", json.dumps(meta), flush=True)
    out = open(a.out, "a")
    out.write(json.dumps({"kind": "meta", **meta}) + "\n")

    def block_quant_w(w):  # [N,K] bf16 -> fp8, scale [N/128, K/128]
        N, K = w.shape
        wb = w.float().view(N // 128, 128, K // 128, 128)
        s = wb.abs().amax(dim=(1, 3)).clamp(min=1e-12) / fmax
        q = (wb / s[:, None, :, None]).clamp(-fmax, fmax).to(fp8).view(N, K)
        return q, s.float().contiguous()

    def chan_quant_w(w):  # per output channel
        s = w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / fmax
        return (w.float() / s).clamp(-fmax, fmax).to(fp8), s.float()

    for name, N, K, calls in SHAPES:
        torch.manual_seed(0)
        w0 = (torch.randn(N, K, device=dev) * 0.02).bfloat16()
        wb_q, wb_s = block_quant_w(w0)
        wc_q, wc_s = chan_quant_w(w0)
        wt_s = (w0.float().abs().amax() / fmax).reshape(1).float()
        wt_q = (w0.float() / wt_s).clamp(-fmax, fmax).to(fp8)
        for M in [int(m) for m in a.ms.split(",")]:
            x = (torch.randn(M, K, device=dev)).bfloat16()
            ref = (x.float() @ w0.float().t())
            xs_static = (x.float().abs().amax() / fmax).reshape(1).float()

            def mk(scheme):
                """-> (bytes per weight copy, make_copy(), fn(copy) -> out[M,N]) or None if not applicable."""
                if scheme == "bf16_vllm":
                    return N * K * 2, lambda: w0.clone(), lambda w: rocm_unquantized_gemm_impl(x, w, None)
                if scheme == "bf16_torch":
                    return N * K * 2, lambda: w0.clone(), lambda w: F.linear(x, w)
                if scheme == "block_triton":
                    def f(c):
                        q, s = per_token_group_quant_fp8(x, 128, dtype=fp8)
                        return w8a8_triton_block_scaled_mm(q, c[0], s, c[1], [128, 128], torch.bfloat16)
                    return N * K + wb_s.numel() * 4, lambda: (wb_q.clone(), wb_s.clone()), f
                if scheme == "block_aiter":
                    def f(c):
                        q, s = q1x128(x, quant_dtype=fp8)
                        return aiter.gemm_a8w8_blockscale(q, c[0], s, c[1], dtype=torch.bfloat16)
                    return N * K + wb_s.numel() * 4, lambda: (wb_q.clone(), wb_s.clone()), f
                if scheme == "ptpc_scaled_mm":
                    def f(c):
                        q, s = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                        return torch._scaled_mm(q, c[0].t(), scale_a=s, scale_b=c[1].t(), out_dtype=torch.bfloat16)
                    return N * K + N * 4, lambda: (wc_q.clone(), wc_s.clone()), f
                if scheme == "ptpc_aiter_ck":
                    def f(c):
                        q, s = qtok(x, quant_dtype=fp8)
                        return aiter.gemm_a8w8_CK(q, c[0], s, c[1], None, torch.bfloat16)
                    return N * K + N * 4, lambda: (wc_q.clone(), wc_s.clone()), f
                if scheme == "pt_wvsplitkq":
                    if M > 4:
                        return None
                    def f(c):
                        q, _ = ops.scaled_fp8_quant(x, xs_static)
                        return ops.wvSplitKQ(c[0], q, torch.bfloat16, xs_static, c[1], cu)
                    return N * K, lambda: (wt_q.clone(), wt_s.clone()), f
                if scheme == "block_triton_nq":
                    qg, sg = per_token_group_quant_fp8(x, 128, dtype=fp8)
                    return (N * K + wb_s.numel() * 4, lambda: (wb_q.clone(), wb_s.clone()),
                            lambda c: w8a8_triton_block_scaled_mm(qg, c[0], sg, c[1], [128, 128], torch.bfloat16))
                if scheme == "block_aiter_nq":
                    qa, sa = q1x128(x, quant_dtype=fp8)
                    return (N * K + wb_s.numel() * 4, lambda: (wb_q.clone(), wb_s.clone()),
                            lambda c: aiter.gemm_a8w8_blockscale(qa, c[0], sa, c[1], dtype=torch.bfloat16))
                if scheme == "ptpc_scaled_mm_nq":
                    qt, st_ = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                    return (N * K + N * 4, lambda: (wc_q.clone(), wc_s.clone()),
                            lambda c: torch._scaled_mm(qt, c[0].t(), scale_a=st_, scale_b=c[1].t(),
                                                       out_dtype=torch.bfloat16))
                if scheme == "ptpc_aiter_ck_nq":
                    qk, sk = qtok(x, quant_dtype=fp8)
                    return (N * K + N * 4, lambda: (wc_q.clone(), wc_s.clone()),
                            lambda c: aiter.gemm_a8w8_CK(qk, c[0], sk, c[1], None, torch.bfloat16))
                if scheme == "pt_wvsplitkq_nq":
                    if M > 4:
                        return None
                    qs, _ = ops.scaled_fp8_quant(x, xs_static)
                    return (N * K, lambda: (wt_q.clone(), wt_s.clone()),
                            lambda c: ops.wvSplitKQ(c[0], qs, torch.bfloat16, xs_static, c[1], cu))
                if scheme == "quant_group":
                    return 0, lambda: None, lambda c: per_token_group_quant_fp8(x, 128, dtype=fp8)[0]
                if scheme == "quant_token":
                    return 0, lambda: None, lambda c: ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)[0]
                raise KeyError(scheme)

            schemes = a.schemes.split(",") if a.schemes else [
                "bf16_vllm", "bf16_torch", "block_triton", "block_aiter", "ptpc_scaled_mm", "ptpc_aiter_ck",
                "pt_wvsplitkq", "block_triton_nq", "block_aiter_nq", "ptpc_scaled_mm_nq", "ptpc_aiter_ck_nq",
                "quant_group", "quant_token"]
            for sch in schemes:
                row = {"kind": "gemm", "shape": name, "N": N, "K": K, "M": M, "calls_per_token": calls,
                       "scheme": sch, "us_per_call": None, "rel_err": None, "copies": None, "error": None}
                try:
                    spec = mk(sch)
                    if spec is None:
                        row["error"] = "not applicable"
                        raise StopIteration
                    nbytes, make, fn = spec
                    R = 64 if nbytes == 0 else max(8, min(1024, math.ceil(a.span_gib * 2**30 / nbytes)))
                    copies = [make() for _ in range(R)]
                    y = fn(copies[0])
                    torch.cuda.synchronize()
                    if sch.startswith("quant"):
                        row["rel_err"] = None
                    else:
                        row["rel_err"] = float((y.float() - ref).norm() / ref.norm())
                    for c in copies[:3]:
                        fn(c)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        with torch.cuda.graph(g, stream=s):
                            for c in copies:
                                fn(c)
                    torch.cuda.current_stream().wait_stream(s)
                    g.replay()
                    torch.cuda.synchronize()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(a.reps):
                        g.replay()
                    e1.record()
                    torch.cuda.synchronize()
                    row["us_per_call"] = e0.elapsed_time(e1) * 1000 / (R * a.reps)
                    row["copies"] = R
                    row["weight_bytes"] = nbytes
                    del g, copies
                except StopIteration:
                    pass
                except Exception as ex:  # record and continue
                    row["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
                torch.cuda.empty_cache()
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{name:14s} M={M:<3d} {sch:15s} "
                      f"{('%.2f us' % row['us_per_call']) if row['us_per_call'] else '-':>10s} "
                      f"err={row['rel_err'] if row['rel_err'] is None else round(row['rel_err'], 4)} "
                      f"{row['error'] or ''}", flush=True)
    out.close()


if __name__ == "__main__":
    t = time.time()
    main()
    print("DONE", round(time.time() - t, 1), "s")
