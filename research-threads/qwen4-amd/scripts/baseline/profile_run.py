"""Offline profiling driver: runs scenarios on one engine, bracketing each with roctx Resume/Pause for rocprofv3 --selected-regions.
usage: profile_run.py OUTDIR SCENARIOS   (SCENARIOS e.g. decode:1,decode:8,decode:32,prefill:8192) ; env PROF_MTP=k"""
import os, sys, json, time, ctypes, random
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams
roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
def resume(): roctx.roctxProfilerResume(0)
def pause(): roctx.roctxProfilerPause(0)
out, scen = sys.argv[1], sys.argv[2].split(",")
mtp = int(os.environ.get("PROF_MTP", "0"))
kw = dict(model=os.environ["MODELS_DIR"] + "/Qwen/Qwen4-35B-A3B-FP8", served_model_name="qwen4", trust_remote_code=True, max_model_len=16384, max_num_batched_tokens=8192, enable_prefix_caching=False)
if mtp: kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": mtp}
llm = LLM(**kw)
eng = llm.llm_engine
rng = random.Random(0)
def prompt(n): return {"prompt_token_ids": [rng.randrange(1000, 100000) for _ in range(n)]}
log = []
def drain():
    while eng.has_unfinished_requests(): eng.step()
def run_decode(c, isl=1024, osl=96, steps=8):
    sp = SamplingParams(temperature=0, max_tokens=osl, ignore_eos=True)
    for i in range(c): eng.add_request(f"d{c}-{i}", prompt(isl), sp)
    gen = {}
    # run until every request has produced >= 8 tokens (all prefilled, in steady decode)
    while len(gen) < c or min(gen.values()) < 8:
        for o in eng.step():
            gen[o.request_id] = len(o.outputs[0].token_ids)
    resume(); t = time.time(); n = 0
    for _ in range(steps):
        eng.step(); n += 1
    pause(); dt = time.time() - t
    log.append({"scenario": f"decode:{c}", "steps": steps, "wall_s_incl_profiler": dt, "mtp_k": mtp})
    drain()
def run_prefill(n):
    sp = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True)
    eng.add_request(f"p{n}", prompt(n), sp)
    resume(); t = time.time(); eng.step(); pause()
    log.append({"scenario": f"prefill:{n}", "steps": 1, "wall_s_incl_profiler": time.time() - t, "mtp_k": mtp})
    drain()
# warm up each scenario shape once without profiling
for s in scen:
    k, v = s.split(":"); v = int(v)
    (run_decode if k == "decode" else run_prefill)(v)
log.clear()
for s in scen:
    k, v = s.split(":"); v = int(v)
    (run_decode if k == "decode" else run_prefill)(v)
json.dump(log, open(os.path.join(out, "scenarios.json"), "w"))
print("PROFILE_DONE", json.dumps(log))
