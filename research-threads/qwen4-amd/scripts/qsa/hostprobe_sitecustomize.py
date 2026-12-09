"""Host-time probe for task #38 (no profiler, no syncs).

Wraps a few functions with perf_counter accumulators once their modules load, and for every
model step with > 64 scheduled tokens prints one JSON line `HOSTPROBE {...}`: wall time of
execute_model and of sample_tokens, and the summed host time and call count of each wrapped
function inside that step. Enabled only when HOSTPROBE=1."""
import functools
import importlib.abc
import importlib.util
import json
import os
import sys
import threading
import time

if os.environ.get("HOSTPROBE") == "1":
    ACC = {}
    STATE = {"on": False, "tokens": 0, "t0": 0.0, "exec_ms": None}

    EVENTS = []  # (key, start event, end event) for keys timed on the GPU too

    def timed(key, f, gpu=False):
        @functools.wraps(f)
        def w(*a, **k):
            if not STATE["on"]:
                return f(*a, **k)
            if gpu:
                import torch
                e0 = torch.cuda.Event(enable_timing=True); e0.record()
            t = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                x = ACC.setdefault(key, [0, 0.0]); x[0] += 1; x[1] += time.perf_counter() - t
                if gpu:
                    e1 = torch.cuda.Event(enable_timing=True); e1.record(); EVENTS.append((key, e0, e1))
        return w

    import gc
    GCT = {"t": 0.0}

    def gc_cb(phase, info):
        if not STATE["on"]:
            return
        if phase == "start":
            GCT["t"] = time.perf_counter()
        else:
            x = ACC.setdefault(f"gc.gen{info.get('generation', -1)}", [0, 0.0])
            x[0] += 1; x[1] += time.perf_counter() - GCT["t"]
    gc.callbacks.append(gc_cb)

    def patch_runner(m):
        C = m.GPUModelRunner
        ex, st = C.execute_model, C.sample_tokens

        @functools.wraps(ex)
        def execute_model(self, scheduler_output, *a, **k):
            n = getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0
            if n > 64:
                ACC.clear(); EVENTS.clear(); STATE.update(on=True, tokens=n, t0=time.perf_counter())
            r = ex(self, scheduler_output, *a, **k)
            if STATE["on"]:
                STATE["exec_ms"] = (time.perf_counter() - STATE["t0"]) * 1e3
                # GPU completion of the step's work, without a host sync: poll an event from a thread.
                import torch
                ev = torch.cuda.Event(); ev.record()
                t0 = STATE["t0"]; STATE["gpu_done_ms"] = None

                def poll(ev=ev, t0=t0):
                    while not ev.query():
                        time.sleep(0.0001)
                    STATE["gpu_done_ms"] = (time.perf_counter() - t0) * 1e3
                th = threading.Thread(target=poll, daemon=True); th.start(); STATE["poll"] = th
            return r

        @functools.wraps(st)
        def sample_tokens(self, *a, **k):
            t = time.perf_counter()
            r = st(self, *a, **k)
            if STATE["on"]:
                STATE["on"] = False
                STATE["step_end_ms"] = (time.perf_counter() - STATE["t0"]) * 1e3
                STATE["poll"].join(timeout=2.0)
                gpu = {}
                for key, e0, e1 in EVENTS:
                    if e1.query():
                        g = gpu.setdefault(key, [0, 0.0]); g[0] += 1; g[1] += e0.elapsed_time(e1)
                print("HOSTPROBE " + json.dumps({
                    "tokens": STATE["tokens"], "execute_model_ms": STATE["exec_ms"],
                    "sample_tokens_ms": (time.perf_counter() - t) * 1e3,
                    "step_ms": STATE["step_end_ms"], "gpu_done_ms": STATE["gpu_done_ms"],
                    "funcs": {k2: [v[0], v[1] * 1e3] for k2, v in ACC.items()},
                    "gpu_span_ms": gpu}), flush=True)
            return r

        C.execute_model, C.sample_tokens = execute_model, sample_tokens

    def patch_qsa(m):
        C = m.Qwen4ExpQSAImpl
        C.forward = timed("qsa_impl.forward", C.forward, gpu=True)
        A = m.Qwen4ExpQSAAttention
        A._run_qsa = timed("qsa_attn._run_qsa", A._run_qsa, gpu=True)
        if hasattr(C, "_aiter_prefill_layout"):
            C._aiter_prefill_layout = timed("qsa_impl._aiter_prefill_layout", C._aiter_prefill_layout)
        if hasattr(C, "_warm_flydsl_prefill"):
            C._warm_flydsl_prefill = timed("qsa_impl._warm_flydsl_prefill", C._warm_flydsl_prefill)

    def patch_indexer(m):
        m.QSAIndexer.forward = timed("qsa_indexer.forward", m.QSAIndexer.forward)

    def patch_ops_qsa(m):
        for n in ("qsa_sparse_paged_attention",):
            if hasattr(m, n): setattr(m, n, timed("ops_qsa." + n, getattr(m, n)))

    def patch_aiter_prefill(m):
        for n in ("run", "gather_kv", "serves"):
            if hasattr(m, n): setattr(m, n, timed("qsa_aiter_prefill." + n, getattr(m, n)))

    def patch_aiter_ops(m):
        if hasattr(m, "qsa_sparse_prefill"):
            m.qsa_sparse_prefill = timed("aiter.qsa_sparse_prefill", m.qsa_sparse_prefill)

    HOOKS = {"vllm.v1.worker.gpu.model_runner": patch_runner,
             "vllm.models.qwen4_exp.amd.qsa": patch_qsa,
             "vllm.models.qwen4_exp.amd.ops.qsa": patch_ops_qsa,
             "vllm.models.qwen4_exp.amd.qsa_indexer": patch_indexer,
             "vllm.models.qwen4_exp.amd.ops.qsa_aiter_prefill": patch_aiter_prefill,
             "aiter.ops.qsa": patch_aiter_ops}

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in HOOKS:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            orig = spec.loader.exec_module

            def exec_module(module, _orig=orig, _name=name):
                _orig(module); HOOKS[_name](module)
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, Finder())
