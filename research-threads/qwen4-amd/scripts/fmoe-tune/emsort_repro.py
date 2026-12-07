"""Standalone repro: force one AITER 1-stage fMoE kernel through aiter.fused_moe via a one-row
AITER_CONFIG_FMOE table, on Qwen4-35B-A3B's MoE shape (E256, top-8, hidden 2048, I 512, FP8 block 128x128
weights, bf16 activations), and compare against a torch reference. Run one (kernel, M) per process so a
GPU fault in one case does not hide the others.
usage: emsort_repro.py KERNEL_SHORT M OUT_JSONL   (KERNEL_SHORT in: ctrl32x128, flat16x128, emsort16x128)"""
import json, os, sys, tempfile
KERNELS = {  # name, flat, xbf16, block_m  (flat/xbf16 from aiter_meta/hsa/gfx942/fmoe/silu manifests)
    "ctrl32x128": ("_ZN5aiter47fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_32x128E", 0, 0, 32),
    "flat16x128": ("_ZN5aiter60fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_flat_pf3E", 1, 1, 16),
    "emsort16x128": ("_ZN5aiter62fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_emsort_16x128_pf3E", 2, 1, 16),
}
short, M, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
kn, flat, xbf16, bm = KERNELS[short]
E, K, H, I = 256, 8, 2048, 512
tok = 1 << (M - 1).bit_length()
hdr = ("gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,"
       "doweight_stage1,block_m,ksplit,us1,kernelName1,err1,us2,kernelName2,err2,us,run_1stage,xbf16,flat,_tag")
row = (f"gfx942,304,{tok},{H},{I},{E},{K},ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fnuz,"
       f"torch.float8_e4m3fnuz,QuantType.per_1x128,1,0,{bm},0,0,{kn},0.0%,0,,0.0%,0,1,{xbf16},{flat},repro")
cfg = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False); cfg.write(hdr + "\n" + row + "\n"); cfg.close()
os.environ["AITER_CONFIG_FMOE"] = cfg.name
import torch, aiter
from aiter import ActivationType, QuantType
from aiter.ops.shuffle import shuffle_weight
from aiter.fused_moe import fused_moe
torch.manual_seed(0)
dev = "cuda"; f8 = torch.float8_e4m3fnuz
x = torch.randn(M, H, dtype=torch.bfloat16, device=dev)
w1f = torch.randn(E, 2 * I, H, device=dev) / H**0.5
w2f = torch.randn(E, H, I, device=dev) / I**0.5
def qblock(w):  # per 128x128 block FP8 quant -> (fp8, scale[E, n/128, k/128], dequant)
    e, n, k = w.shape; b = w.view(e, n // 128, 128, k // 128, 128)
    s = b.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-8) / torch.finfo(f8).max
    q = (b / s).to(f8); return q.view(e, n, k), s.view(e, n // 128, k // 128).float(), (q.float() * s).view(e, n, k)
w1q, w1s, w1d = qblock(w1f); w2q, w2s, w2d = qblock(w2f)
logits = torch.randn(M, E, device=dev)
tw, ti = torch.topk(torch.softmax(logits, -1), K, dim=-1); tw = (tw / tw.sum(-1, keepdim=True)).float(); ti = ti.to(torch.int32)
ref = torch.zeros(M, H, device=dev)
xf = x.float()
for j in range(K):
    e = ti[:, j].long()
    g = torch.einsum("mh,mnh->mn", xf, w1d[e]); gate, up = g[:, :I], g[:, I:]
    a = torch.nn.functional.silu(gate) * up
    ref += tw[:, j:j+1] * torch.einsum("mi,mhi->mh", a, w2d[e])
rec = {"kernel": short, "kernel_name": kn, "M": M, "token_tier": tok, "flat": flat, "xbf16": xbf16,
       "aiter": getattr(aiter, "__version__", None), "torch": torch.__version__,
       "device": torch.cuda.get_device_name(0), "status": None, "rel_l2_vs_ref": None, "max_abs_vs_ref": None,
       "nan_count": None}
try:
    y = fused_moe(x, shuffle_weight(w1q, (16, 16)), shuffle_weight(w2q, (16, 16)), tw, ti,
                  activation=ActivationType.Silu, quant_type=QuantType.per_1x128,
                  w1_scale=w1s, w2_scale=w2s)
    torch.cuda.synchronize()
    yf = y.float()
    rec.update(status="ran", nan_count=int(torch.isnan(yf).sum()),
               rel_l2_vs_ref=float((yf - ref).norm() / ref.norm()), max_abs_vs_ref=float((yf - ref).abs().max()))
except Exception as ex:  # a GPU memory fault kills the process before this; the wrapper records that
    rec.update(status=f"exception: {type(ex).__name__}: {str(ex)[:200]}")
open(out, "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec))
