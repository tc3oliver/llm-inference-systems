"""Correctness and per-site timing of one HC combine_and_mix site at decode rows on gfx942.

Arms: `aiter` = the image's AITER FlyDSL two-stage op (what vLLM runs with VLLM_ROCM_USE_AITER=1 at <= 4 tokens),
`fused` = hc_fused.cu (one launch). Correctness: both against AITER's fp32 reference oracle (gr_combine_and_mix),
and against each other. Timing: a CUDA graph of NSITE sites with distinct weights (80 by default: more than fits in
the 256 MB memory-side cache, as in the served model's 78 sites), replayed; us per site = graph time / NSITE.
No prompt text is involved; inputs are seeded random tensors.

Usage: python bench_hc.py OUT.jsonl [EXT_DIR]
"""
import json
import os
import statistics
import sys

import torch
from aiter.ops.flydsl.kernels.hyper_connection_gated_residual import (
    flydsl_gr_two_stage_combine_and_mix,
    fold_norm_weight,
)
from aiter.ops.flydsl.kernels.hyper_connection_gated_residual.reference import (
    gr_combine_and_mix,
)
from torch.utils.cpp_extension import load

HC, HS, R, NINJ = 4, 2048, 256, 4
HID, NPAD = HC * HS, 272
EPS = 1e-6
out_path = sys.argv[1]
ext_dir = sys.argv[2] if len(sys.argv) > 2 else "/tmp/hcext"
os.makedirs(ext_dir, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
ext = load("hc_fused_ext", [os.path.join(here, "hc_fused.cu")], build_directory=ext_dir,
           extra_cuda_cflags=["-O3", "--offload-arch=gfx942"], verbose=False)
dev = "cuda"
NSITE = int(os.environ.get("NSITE", "80"))
ROWS = [int(r) for r in os.environ.get("ROWS", "1,2,4,8").split(",")]


def make_site(g):
    w_dn = (torch.randn(R, HID, generator=g, device=dev) * HID ** -0.5).bfloat16()
    w_inj = (torch.randn(NINJ, HID, generator=g, device=dev) * HID ** -0.5).bfloat16()
    w_up = (torch.randn(HID, R, generator=g, device=dev) * R ** -0.5).bfloat16()
    norm_w = (torch.randn(HID, generator=g, device=dev) * 0.1).bfloat16()
    merged = torch.zeros(NPAD, HID, dtype=torch.bfloat16, device=dev)
    merged[:R], merged[R:R + NINJ] = w_dn, w_inj
    folded = fold_norm_weight(w_down_merged=merged, norm_weight=norm_w, hc_count=HC)
    return {"w_dn": w_dn, "w_inj": w_inj, "w_up": w_up, "norm_w": norm_w, "folded": folded.contiguous()}


def make_inputs(g, m):
    res = torch.randn(m, HID, generator=g, device=dev).bfloat16()
    y = torch.randn(m, HS, generator=g, device=dev).bfloat16()
    injbuf = torch.randn(m, NPAD, generator=g, device=dev).bfloat16()
    return res, y, injbuf[:, R:R + NINJ]


counter = torch.zeros(1, dtype=torch.int32, device=dev)


def run_fused(site, res, y, inj, bufs):
    r2, packed, lora, x = bufs
    ext.hc_fused(res, y, inj, inj.stride(0), site["folded"], site["norm_w"], site["w_up"], r2, packed, NINJ, lora,
                 counter, x, EPS)
    return r2, x, packed[:, R:R + NINJ]


def run_aiter(site, res, y, inj):
    return flydsl_gr_two_stage_combine_and_mix(
        residual=res, block_output=y, injection=inj, norm_weight=site["norm_w"], w_down=site["folded"][:R],
        w_up=site["w_up"], w_inject=site["folded"][R:R + NINJ], hc_count=HC, eps=EPS,
        w_down_merged=site["folded"], fold_w=True)


def fused_bufs(m):
    return (torch.empty(m, HID, dtype=torch.bfloat16, device=dev), torch.zeros(m, NPAD, dtype=torch.bfloat16, device=dev),
            torch.empty(m, R, dtype=torch.bfloat16, device=dev), torch.empty(m, HS, dtype=torch.bfloat16, device=dev))


def err(a, b):
    a, b = a.float(), b.float()
    return {"max_abs": (a - b).abs().max().item(), "rel": ((a - b).norm() / b.norm().clamp_min(1e-12)).item()}


def time_graph(fn, n_rep=20, rounds=7):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    per = []
    for _ in range(rounds):
        g.replay()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n_rep):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        per.append(a.elapsed_time(b) * 1000 / n_rep)
    return statistics.median(per), per


rows_out = []
g = torch.Generator(device=dev).manual_seed(0)
sites = [make_site(g) for _ in range(NSITE)]
props = torch.cuda.get_device_properties(0)
rows_out.append({"kind": "meta", "device": props.name, "arch": props.gcnArchName, "cu": props.multi_processor_count,
                 "pci_bus_id": props.pci_bus_id, "nsite": NSITE, "torch": torch.__version__})
for m in ROWS:
    res, y, inj = make_inputs(g, m)
    site = sites[0]
    ref_r2, ref_x, ref_inj = gr_combine_and_mix(res, y, inj, site["norm_w"], site["w_dn"], site["w_up"],
                                                site["w_inj"], HC, EPS)
    a_r2, a_x, a_inj = run_aiter(site, res, y, inj)
    bufs = fused_bufs(m)
    f_r2, f_x, f_inj = run_fused(site, res, y, inj, bufs)
    # repeated launches: bitwise stable (the counter epoch advances each time)
    f_x2 = run_fused(site, res, y, inj, bufs)[1].clone()
    for _ in range(200):
        run_fused(site, res, y, inj, bufs)
    stable = bool(torch.equal(f_x2, bufs[3]))
    rec = {"kind": "check", "rows": m, "stable_200": stable}
    for name, (r2, x, ij) in {"aiter": (a_r2, a_x, a_inj), "fused": (f_r2, f_x, f_inj)}.items():
        rec[name] = {"r2": err(r2, ref_r2), "x": err(x, ref_x), "inj": err(ij, ref_inj)}
    rec["fused_vs_aiter"] = {"r2_equal": bool(torch.equal(f_r2, a_r2)), "x": err(f_x, a_x), "inj": err(f_inj, a_inj)}
    rec["max_resident_blocks"] = ext.hc_fused_max_resident(m)
    # Publication stress: STRESS launches alternating two inputs while a side stream runs large matmuls that occupy
    # CUs and delay blocks; every launch must equal its input's first result (a missed wait would read stale lora).
    res_b, y_b, inj_b = make_inputs(g, m)
    want = [run_fused(site, res, y, inj, bufs)[1].clone(), run_fused(site, res_b, y_b, inj_b, bufs)[1].clone()]
    side = torch.cuda.Stream()
    big = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    bad = 0
    n_stress = int(os.environ.get("STRESS", "2000"))
    outs = []
    for i in range(n_stress):
        if i % 50 == 0:
            with torch.cuda.stream(side):
                for _ in range(4):
                    big = (big @ big) * 1e-3
        args = (res, y, inj) if i % 2 == 0 else (res_b, y_b, inj_b)
        x_i = run_fused(site, *args, fused_bufs(m))[1]
        outs.append((i % 2, x_i))
        if len(outs) >= 100:
            torch.cuda.synchronize()
            bad += sum(not torch.equal(o, want[k]) for k, o in outs)
            outs = []
    torch.cuda.synchronize()
    bad += sum(not torch.equal(o, want[k]) for k, o in outs)
    rec["stress"] = {"launches": n_stress, "mismatched": int(bad)}
    rows_out.append(rec)
    print(json.dumps(rec))

    # chain of NSITE sites, each its own weights and input buffers
    ins = [make_inputs(g, m) for _ in range(NSITE)]
    fb = [fused_bufs(m) for _ in range(NSITE)]

    def chain_aiter(ins=ins):
        for i in range(NSITE):
            run_aiter(sites[i], *ins[i])

    def chain_fused(ins=ins, fb=fb):
        for i in range(NSITE):
            run_fused(sites[i], *ins[i], fb[i])

    for arm, fn in (("aiter", chain_aiter), ("fused", chain_fused), ("aiter", chain_aiter), ("fused", chain_fused)):
        med, per = time_graph(fn)
        r = {"kind": "time", "rows": m, "arm": arm, "us_per_site": med / NSITE,
             "rounds_us_per_site": [p / NSITE for p in per]}
        rows_out.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "rounds_us_per_site"}))
with open(out_path, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows_out)
