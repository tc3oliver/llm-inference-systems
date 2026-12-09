"""Split the profiled prefix-hit prefill step (task #38) into components.

usage: prefix_hit_trace_analyze.py PROF_ROOT   (PROF_ROOT/r<round>-<arm>/dp0_*.pt.trace.json)
One JSON line per round. The step is the `execute_context_1(...)` annotation. Components, host
(python_function wall, profiled, so inflated) and GPU (kernel durations of launches issued inside):
  qsa_forward      Qwen4ExpQSAImpl.forward (all of the QSA attention call, 10 layers)
  aiter_run        qsa_aiter_prefill.run   (gather + kernel wrapper + plan)
  gather_kv        qsa_aiter_prefill.gather_kv
  aiter_kernel     aiter/ops/qsa.py qsa_sparse_prefill (FlyDSL wrapper incl. host plan)
  serves           qsa_aiter_prefill.serves + Qwen4ExpQSAImpl._aiter_prefill_layout
  triton_attn      ops/qsa.py qsa_sparse_paged_attention (off arm)
"""
import bisect
import glob
import json
import os
import sys

KEYS = {"qsa_forward": "amd/qsa.py(33", "aiter_run": "qsa_aiter_prefill.py(", "gather_kv": "gather_kv",
        "aiter_kernel": "aiter/ops/qsa.py(", "serves": ("serves", "_aiter_prefill_layout"),
        "triton_attn": "qsa_sparse_paged_attention"}


def match(key, name):
    pat = KEYS[key]
    if key == "qsa_forward":
        return "vllm/models/qwen4_exp/amd/qsa.py(" in name and name.endswith(": forward")
    if key == "aiter_run":
        return "qsa_aiter_prefill.py(" in name and name.endswith(": run")
    if isinstance(pat, tuple):
        return any(name.endswith(": " + p) for p in pat)
    return pat in name and (key != "aiter_kernel" or name.endswith("qsa_sparse_prefill"))


for d in sorted(glob.glob(os.path.join(sys.argv[1], "r*-*"))):
    f = [x for x in glob.glob(d + "/dp0_*.pt.trace.json")]
    if not f:
        continue
    with open(f[0]) as fi:
        ev = json.load(fi)["traceEvents"]
    st = next(e for e in ev if e.get("cat") == "user_annotation" and e["name"].startswith("execute_context_1"))
    a, b = st["ts"], st["ts"] + st["dur"]
    launches = {e["args"]["correlation"]: e for e in ev if e.get("cat") == "cuda_runtime"
                and "correlation" in e.get("args", {}) and a <= e["ts"] <= b}
    kern = [e for e in ev if e.get("cat") == "kernel" and e["args"].get("correlation") in launches]
    pf = [e for e in ev if e.get("cat") == "python_function" and a <= e["ts"] <= b]
    out = {"round": os.path.basename(d), "step_name": st["name"], "step_ms": st["dur"] / 1e3,
           "gpu_kernel_ms": sum(k["dur"] for k in kern) / 1e3,
           "gpu_span_ms": (max(k["ts"] + k["dur"] for k in kern) - min(k["ts"] for k in kern)) / 1e3,
           "launches": len(launches)}
    for key in KEYS:
        ivs = sorted((e["ts"], e["ts"] + e["dur"]) for e in pf if match(key, e["name"]))
        # drop nested duplicates (a function calling itself through a wrapper)
        top = []
        for s, t in ivs:
            if top and s < top[-1][1]:
                continue
            top.append((s, t))
        starts = [s for s, _ in top]
        g, n = 0.0, 0
        for k in kern:
            ts = launches[k["args"]["correlation"]]["ts"]
            i = bisect.bisect_right(starts, ts) - 1
            if i >= 0 and ts <= top[i][1]:
                g += k["dur"]; n += 1
        out[key] = {"calls": len(top), "host_ms": sum(t - s for s, t in top) / 1e3,
                    "gpu_ms": g / 1e3, "kernels": n}
    print(json.dumps(out))
