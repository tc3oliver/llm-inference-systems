"""Capture real MoE-input activations and router logits of Qwen4-35B-A3B-FP8 (task #46).
Runs an offline vLLM engine in-process (eager), hooks the MoE runner's _apply_quant_method and keeps,
for layers 0/20/39, up to CAP prefill rows and CAP decode rows (bf16 hidden states + fp32 router logits)."""
import os

import torch

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import vllm.model_executor.layers.fused_moe.runner.moe_runner as mr

LAYERS = {0, 20, 39}; CAP = 512
store = {}
cls = [o for o in vars(mr).values() if isinstance(o, type) and "_apply_quant_method" in o.__dict__]
assert cls, "no runner class"
for C in cls:
    orig = C._apply_quant_method
    def wrapped(self, *a, _orig=orig, **k):
        hs, rl = k.get("hidden_states"), k.get("router_logits")
        name = str(getattr(self, "layer_name", "") or "")
        try:
            idx = int(name.split("layers.")[1].split(".")[0]) if "layers." in name and "mtp" not in name else None
        except (IndexError, ValueError):
            idx = None
        if idx in LAYERS and hs is not None and rl is not None:
            kind = "decode" if hs.shape[0] <= 64 else "prefill"
            d = store.setdefault((idx, kind), {"x": [], "logits": [], "n": 0})
            if d["n"] < CAP:
                take = min(CAP - d["n"], hs.shape[0])
                d["x"].append(hs[:take].detach().to(torch.bfloat16).cpu()); d["logits"].append(rl[:take].detach().float().cpu()); d["n"] += take
        return _orig(self, *a, **k)
    C._apply_quant_method = wrapped
from vllm import LLM, SamplingParams

llm = LLM(model="/model", enforce_eager=True, max_model_len=4096, gpu_memory_utilization=0.85, trust_remote_code=True,
          max_num_seqs=16, seed=0)
with open("/x/prompts.txt") as fh:
    prompts = [line.strip() for line in fh if line.strip()]
llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=48))
out = {f"L{i}-{k}": {"x": torch.cat(v["x"]), "logits": torch.cat(v["logits"])} for (i, k), v in store.items()}
print({k: tuple(v["x"].shape) for k, v in out.items()}, cls)
torch.save(out, "/x/acts.pt")
