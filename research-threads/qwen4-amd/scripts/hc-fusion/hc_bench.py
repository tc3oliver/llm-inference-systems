import sys, torch, json
sys.path.insert(0, "/w")
from hc_fused_py import hc_fused
from aiter.ops.flydsl.kernels.hyper_connection_gated_residual import flydsl_gr_two_stage_combine_and_mix, fold_norm_weight
torch.manual_seed(0); dev = "cuda"; bf = torch.bfloat16
NL = 78
ws = []
for _ in range(NL):
    wd = (torch.randn(272, 8192, device=dev) * 0.02).to(bf); wu = (torch.randn(8192, 256, device=dev) * 0.05).to(bf)
    nw = (torch.randn(2048, device=dev) * 0.1).to(bf)
    ws.append((fold_norm_weight(wd, nw, 4), wu, nw))
flush = torch.empty(1 << 30, dtype=torch.uint8, device=dev)
def chain(M, impl):
    res = torch.randn(M, 8192, device=dev).to(bf); bo = torch.randn(M, 2048, device=dev).to(bf); inj = torch.randn(M, 272, device=dev).to(bf)[:, 256:260]
    for fw, wu, nw in ws:
        if impl == "aiter":
            res, bo, inj = flydsl_gr_two_stage_combine_and_mix(res, bo, inj, nw, fw[:256], wu, fw[256:260], 4, 1e-6, w_down_merged=fw, fold_w=True)
            bo = torch.cat([bo, bo], 1)[:, :2048] if bo.shape[1] != 2048 else bo
        else:
            res, bo, inj = hc_fused(res, bo, inj, nw, fw, wu, 1e-6)
    return res
out = {}
for M in tuple(int(x) for x in __import__("os").environ.get("MS","1,2,4").split(",")):
    for impl in ("aiter", "mine"):
        for _ in range(3): chain(M, impl)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): chain(M, impl)
        ts = []
        for _ in range(20):
            flush.fill_(1); torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); g.replay(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) * 1000 / NL)
        ts.sort(); out[f"M{M}-{impl}"] = round(ts[len(ts) // 2], 3)
        print(f"M={M} {impl}: median {ts[len(ts)//2]:.3f} us/site  min {ts[0]:.3f} max {ts[-1]:.3f}", flush=True)
print(json.dumps(out))
