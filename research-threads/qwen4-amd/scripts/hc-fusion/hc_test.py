import sys, torch, time
sys.path.insert(0, "/w")
from hc_fused_py import hc_fused
from aiter.ops.flydsl.kernels.hyper_connection_gated_residual import flydsl_gr_two_stage_combine_and_mix, fold_norm_weight
from aiter.ops.flydsl.kernels.hyper_connection_gated_residual.reference import gr_combine_and_mix
torch.manual_seed(0); dev = "cuda"; bf = torch.bfloat16
def mk(nw_sets=1):
    wd = (torch.randn(272, 8192, device=dev) * 0.02).to(bf)
    wu = (torch.randn(8192, 256, device=dev) * 0.05).to(bf)
    nw = (torch.randn(2048, device=dev) * 0.1).to(bf)
    return wd, wu, nw
def run(M, wd, wu, nw, buf):
    res = torch.randn(M, 8192, device=dev).to(bf) * 2
    bo = torch.randn(M, 2048, device=dev).to(bf)
    prev = torch.randn(M, 272, device=dev).to(bf)
    inj = prev[:, 256:260]
    folded = fold_norm_weight(wd, nw, 4)
    ref = gr_combine_and_mix(res, bo, inj, nw, folded[:256], wu, folded[256:260], 4, eps=1e-6) if False else None
    a = flydsl_gr_two_stage_combine_and_mix(res, bo, inj, nw, folded[:256], wu, folded[256:260], 4, 1e-6, w_down_merged=folded, fold_w=True)
    b = hc_fused(res, bo, inj, nw, folded, wu, 1e-6)
    # fp32 reference (unfolded) 
    ref = gr_combine_and_mix(res, bo, inj, nw, wd[:256], wu, wd[256:260], 4, 1e-6)
    names = ["r2", "block_input", "inj"]
    for n, x, y, z in zip(names, a, b, ref):
        d_ab = (x.float() - y.float()).abs().max().item(); d_ar = (x.float() - z.float()).abs().max().item(); d_br = (y.float() - z.float()).abs().max().item()
        sc = z.float().abs().max().item()
        print(f"M={M} {n}: |aiter-mine|={d_ab:.4g} |aiter-ref|={d_ar:.4g} |mine-ref|={d_br:.4g} (ref max {sc:.3g})")
for M in (1, 2, 3, 4): 
    wd, wu, nw = mk(); run(M, wd, wu, nw, None)
