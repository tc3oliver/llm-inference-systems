"""Fused-MoE microbenchmark variants, to find why benchmark_moe.py understates in-model gains.

usage: mb_moe.py OUT_JSONL TAG M[,M...] [--layers L] [--calls C] [--ascale rand|none] [--iters N] [--prof]

Shape: Qwen4-35B-A3B TP1 (E=256, top-8, hidden 2048, intermediate 512 -> w1 [E,1024,2048], w2 [E,2048,512]),
FP8 (platform dtype) weights with [128,128] block scales, bf16 activations. AITER off (TritonExperts path
through fused_experts). The MoE config is whatever vLLM selects: mount the tuned JSON or not.

- --layers L: L independent weight sets (each 768 MiB). One graph captures C calls; call j uses weight set
  j % L and its own gating row. L=1, C=10, --same-routing, --ascale rand reproduces benchmark_moe.
- --same-routing: all C calls of a replay share one gating row (benchmark_moe does this); otherwise each
  call routes independently. A new gating is drawn before every replay either way.
- --ascale rand: static random a1/a2 scales as benchmark_moe passes them; none: dynamic per-token-group
  activation quant as the model does.
- Reported: graph replay time / C, mean over --iters replays (new gating before each replay).
- --prof: bracket the timed replays with roctx resume/pause for rocprofv3 --selected-regions.
"""
import argparse, ctypes, json, time
import torch
from vllm.platforms import current_platform
from vllm.model_executor.layers.fused_moe import fused_experts, fused_topk
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("tag"); p.add_argument("ms")
p.add_argument("--layers", type=int, default=1); p.add_argument("--calls", type=int, default=10)
p.add_argument("--ascale", default="none"); p.add_argument("--iters", type=int, default=50)
p.add_argument("--prof", action="store_true")
p.add_argument("--same-routing", action="store_true")
a = p.parse_args()
torch.set_default_device("cuda"); torch.manual_seed(0)
E, TOPK, H, I = 256, 8, 2048, 512
FP8 = current_platform.fp8_dtype()
roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1") if a.prof else None

def wset():
    w1 = torch.randn(E, 2 * I, H, dtype=torch.bfloat16).to(FP8)
    w2 = torch.randn(E, H, I, dtype=torch.bfloat16).to(FP8)
    s1 = torch.rand(E, (2 * I + 127) // 128, (H + 127) // 128, dtype=torch.float32) * 1e-2
    s2 = torch.rand(E, (H + 127) // 128, (I + 127) // 128, dtype=torch.float32) * 1e-2
    return w1, w2, s1, s2

W = [wset() for _ in range(a.layers)]
for M in [int(m) for m in a.ms.split(",")]:
    x = torch.randn(M, H, dtype=torch.bfloat16)
    gating = torch.empty(a.calls, M, E, dtype=torch.float32)
    a1 = torch.randn(1, dtype=torch.float32) if a.ascale == "rand" else None
    a2 = torch.randn(1, dtype=torch.float32) if a.ascale == "rand" else None
    qcs = [FusedMoEQuantConfig.make(quant_dtype=FP8, w1_scale=w[2], w2_scale=w[3], a1_scale=a1, a2_scale=a2,
                                    per_act_token_quant=False, per_out_ch_quant=False, block_shape=[128, 128])
           for w in W]

    def run():
        for j in range(a.calls):
            w = W[j % a.layers]
            tw, ti, _ = fused_topk(x, gating[j], TOPK, renormalize=True)
            fused_experts(x, w[0], w[1], tw, ti, quant_config=qcs[j % a.layers])

    def new_gating():
        gating.copy_(torch.randn(1, M, E).expand(a.calls, M, E) if a.same_routing else torch.randn(a.calls, M, E))

    new_gating(); run(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g):
            run()
    torch.cuda.synchronize()
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    lat = []
    if roctx: roctx.roctxProfilerResume(0)
    for i in range(a.iters):
        new_gating(); torch.cuda.synchronize()
        st.record(); g.replay(); en.record(); en.synchronize()
        lat.append(st.elapsed_time(en) * 1000 / a.calls)
    if roctx: roctx.roctxProfilerPause(0)
    lat.sort()
    rec = {"tag": a.tag, "M": M, "layers": a.layers, "calls": a.calls, "ascale": a.ascale, "same_routing": a.same_routing, "iters": a.iters,
           "us_per_call_mean": sum(lat) / len(lat), "us_per_call_median": lat[len(lat) // 2],
           "us_per_call_min": lat[0], "us_per_call_max": lat[-1], "prof": a.prof}
    print(json.dumps(rec)); open(a.out, "a").write(json.dumps(rec) + "\n")
    del g; torch.cuda.synchronize()
