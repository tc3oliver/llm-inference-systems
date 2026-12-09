"""Log every dense BF16 GEMM shape vLLM issues for Qwen4 at decode: eager, in-process engine, torch.profiler
with record_shapes. Writes one JSON row per (op, input shapes) with call counts. No prompt text is stored."""
import collections, json, os, sys
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from vllm import LLM, SamplingParams

out, mtp = sys.argv[1], int(sys.argv[2])
kw = dict(model="/model", trust_remote_code=True, tensor_parallel_size=1, enforce_eager=True, max_model_len=4096,
          gpu_memory_utilization=0.85, limit_mm_per_prompt={"image": 0, "video": 0}, seed=0, max_num_seqs=8)
if mtp:
    kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": mtp}
llm = LLM(**kw)
sp = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
ids = [[100 + i for i in range(64)]]
llm.generate([{"prompt_token_ids": ids[0]}], sp)  # warm
res = {}
for batch in (1, 8):
    prompts = [{"prompt_token_ids": [100 + (j * 7 + i) % 5000 for i in range(64)]} for j in range(batch)]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as prof:
        llm.generate(prompts, sp)
    c = collections.Counter()
    for e in prof.events():
        if e.name in ("vllm::rocm_unquantized_gemm", "aten::linear", "aten::mm", "aten::addmm", "vllm::rocm_unquantized_gemm_impl"):
            c[(e.name, json.dumps(e.input_shapes))] += 1
    res[batch] = c
with open(out, "w") as f:
    for batch, c in res.items():
        for (name, shp), n in sorted(c.items(), key=lambda kv: -kv[1]):
            f.write(json.dumps({"batch": batch, "mtp": mtp, "op": name, "input_shapes": json.loads(shp), "count": n}) + "\n")
print("WROTE", out)
