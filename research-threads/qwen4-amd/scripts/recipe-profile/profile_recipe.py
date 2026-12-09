"""Offline profiling driver for the recipe configuration (AITER on, optional MTP k, prefix caching on, max-model-len auto).
usage: profile_recipe.py OUTDIR SCENARIOS CORPUS_DIR   (SCENARIOS e.g. decode:1,decode:8); env PROF_MTP=k, MODEL_PATH=checkpoint dir
Prompts are 1024-token windows of ordinary text from CORPUS_DIR/*.md, so MTP acceptance is that of natural text.
Each scenario: warm up unprofiled, then 16 timed unprofiled steps, then 8 steps inside the roctx region."""
import os, sys, json, time, ctypes, glob
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams
roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
def resume(): roctx.roctxProfilerResume(0)
def pause(): roctx.roctxProfilerPause(0)
out, scen, corpus = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
mtp = int(os.environ.get("PROF_MTP", "0"))
kw = dict(model=os.environ["MODEL_PATH"], served_model_name="qwen4", trust_remote_code=True,
          max_model_len=-1, enable_prefix_caching=True)
if mtp:
    kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": mtp, "index_share_for_mtp_iteration": True, "draft_lm_head_quantization": "fp8"}
llm = LLM(**kw)
eng = llm.llm_engine
tok = llm.get_tokenizer()
text = "\n".join(open(f).read() for f in sorted(glob.glob(corpus + "/*.md")))
ids = tok(text, add_special_tokens=False)["input_ids"]
state = {"off": 0}
def prompt(n):
    p = ids[state["off"]: state["off"] + n]; state["off"] += n + 97
    if len(p) < n: state["off"] = 0; p = ids[:n]
    return {"prompt_token_ids": p}
log = []
def drain():
    while eng.has_unfinished_requests(): eng.step()
def run_decode(c, profiled, isl=1024, osl=160, steps=8):
    sp = SamplingParams(temperature=0, max_tokens=osl, ignore_eos=True)
    tag = f"d{c}-{time.time_ns()}"
    for i in range(c): eng.add_request(f"{tag}-{i}", prompt(isl), sp)
    gen = {}
    def step():
        for o in eng.step(): gen[o.request_id] = len(o.outputs[0].token_ids)
    while len(gen) < c or min(gen.values()) < 8: step()
    n0 = sum(gen.values())
    t = time.time()
    for _ in range(16): step()
    dt = time.time() - t; n1 = sum(gen.values())
    rec = {"scenario": f"decode:{c}", "mtp_k": mtp, "timed_steps": 16, "timed_wall_s": dt, "timed_tokens": n1 - n0}
    if profiled:
        n2 = sum(gen.values())
        resume(); t = time.time()
        for _ in range(steps): step()
        pause(); dt2 = time.time() - t
        rec.update({"steps": steps, "wall_s_incl_profiler": dt2, "profiled_tokens": sum(gen.values()) - n2})
        log.append(rec)
    drain()
for s in scen:
    k, v = s.split(":"); run_decode(int(v), False)
for s in scen:
    k, v = s.split(":"); run_decode(int(v), True)
json.dump(log, open(os.path.join(out, "scenarios.json"), "w"))
print("PROFILE_DONE", json.dumps(log))
