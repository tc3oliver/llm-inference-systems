"""Path probe for task #55 (SGPROBE=1): counts, per process, calls of Qwen3MoeMLP.forward that apply the shared-expert
gate, and (patched arm) calls of fused_shared_expert_gate split into kernel path and PyTorch fallback, with the first
input shape and dtypes. Prints `SGPROBE {...}` at call counts 1, 10, 100, ... Python-side only: calls replayed inside
a CUDA graph are not counted, so the counts cover warmup, capture and eager steps."""
import functools
import importlib.abc
import importlib.util
import json
import os
import sys

if os.environ.get("SGPROBE") == "1":
    C = {"mlp_gate_calls": 0, "fused_kernel": 0, "fused_fallback": 0, "first": None}

    def report(key):
        n = C[key]
        if n and (n & (n - 1) == 0 or str(n).rstrip("0") == "1"):
            print("SGPROBE " + json.dumps({"pid": os.getpid(), "event": key, **C}), flush=True)

    def patch_qwen3_moe(m):
        orig = m.Qwen3MoeMLP.forward

        @functools.wraps(orig)
        def forward(self, x):
            if self.expert_gate is not None:
                C["mlp_gate_calls"] += 1
                report("mlp_gate_calls")
            return orig(self, x)
        m.Qwen3MoeMLP.forward = forward

    def patch_gate(m):
        orig = m.fused_shared_expert_gate

        @functools.wraps(orig)
        def fused(x, weight, out):
            kernel = (x.ndim == 2 and out.ndim == 2 and weight.ndim == 2 and weight.shape[0] == 1
                      and x.shape == out.shape and weight.shape[1] == x.shape[1]
                      and x.stride(1) == 1 and out.stride(1) == 1 and weight.stride(1) == 1)
            key = "fused_kernel" if kernel else "fused_fallback"
            C[key] += 1
            if C["first"] is None:
                C["first"] = {"x": list(x.shape), "x_dtype": str(x.dtype), "w": list(weight.shape),
                              "w_dtype": str(weight.dtype), "out_dtype": str(out.dtype)}
            report(key)
            return orig(x, weight, out)
        m.fused_shared_expert_gate = fused

    HOOKS = {"vllm.model_executor.models.qwen3_moe": patch_qwen3_moe,
             "vllm.model_executor.layers.fused_moe.shared_expert_gate": patch_gate}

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
                _orig(module)
                HOOKS[_name](module)
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, Finder())
