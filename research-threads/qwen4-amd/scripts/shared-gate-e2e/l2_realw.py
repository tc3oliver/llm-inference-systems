"""l2_realw.py ACTS_PT OUT_JSONL -- task #55: the shared-expert gate tail on REAL weights and inputs.
For layers 0/20/39 of Qwen4-35B-A3B-FP8 (shared expert and its gate are BF16 in the checkpoint) and the captured
MoE-input rows (task #46's acts.pt, decode and prefill, 512 each): the shared expert in BF16 as the model runs it,
then the gate tail two ways, the stock `sigmoid(rocm_unquantized_gemm(x, wg)) * out` and vllm#43190's
`fused_shared_expert_gate(x, wg, out)`. Relative L2 and max abs against an fp32 reference of the whole shared expert,
and fused against stock."""
import json
import sys

import torch
import torch.nn.functional as F
import vllm.model_executor.layers.utils  # noqa: F401  registers torch.ops.vllm.rocm_unquantized_gemm
from safetensors import safe_open
from vllm.model_executor.layers.fused_moe.shared_expert_gate import (
    fused_shared_expert_gate,
)

acts_pt, out_jsonl = sys.argv[1], sys.argv[2]
M = "/model"
with open(f"{M}/model.safetensors.index.json") as fh:
    wmap = json.load(fh)["weight_map"]


def get(name):
    with safe_open(f"{M}/{wmap[name]}", framework="pt", device="cuda") as f:
        return f.get_tensor(name)


acts = torch.load(acts_pt)
rows = []
for L in (0, 20, 39):
    p = f"model.language_model.layers.{L}.mlp"
    wg_, wu, wd = (get(f"{p}.shared_expert.{n}_proj.weight") for n in ("gate", "up", "down"))
    wgate = get(f"{p}.shared_expert_gate.weight")
    assert wgate.dtype == torch.bfloat16 and tuple(wgate.shape) == (1, 2048), (wgate.dtype, wgate.shape)
    for src in ("decode", "prefill"):
        x = acts[f"L{L}-{src}"]["x"].cuda()
        xf = x.float()
        ref = torch.sigmoid(xf @ wgate.float().T) * ((F.silu(xf @ wg_.float().T) * (xf @ wu.float().T)) @ wd.float().T)
        h = (F.silu((x @ wg_.T).float()) * (x @ wu.T).float()).bfloat16()
        out = h @ wd.T
        stock = torch.sigmoid(torch.ops.vllm.rocm_unquantized_gemm(x, wgate, None)) * out
        fused = fused_shared_expert_gate(x, wgate, out)
        n = ref.norm()
        for name, v in (("stock", stock), ("fused", fused)):
            rows.append({"layer": L, "src": src, "rows": x.shape[0], "variant": name,
                         "rel_l2_vs_fp32": ((v.float() - ref).norm() / n).item(),
                         "max_abs_vs_fp32": (v.float() - ref).abs().max().item(), "ref_rms": ref.pow(2).mean().sqrt().item()})
        rows.append({"layer": L, "src": src, "rows": x.shape[0], "variant": "fused_vs_stock",
                     "rel_l2_vs_fp32": ((fused.float() - stock.float()).norm() / n).item(),
                     "max_abs_vs_fp32": (fused.float() - stock.float()).abs().max().item(),
                     "bitwise_equal": bool(torch.equal(fused, stock))})
with open(out_jsonl, "w") as fh:
    fh.writelines(json.dumps(r) + "\n" for r in rows)
for r in rows:
    print(r)
