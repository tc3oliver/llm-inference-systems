"""Dispatch probe: does oMLX's fused Qwen4 GDN path accept each layer's projections?

On import of `omlx.patches.qwen35_gdn_prework` it wraps the per-layer plan builders and the
per-call plan lookups, without changing any result:

- `_build_qwen4_decode_plan` / `_build_qwen4_verify_plan` run once per layer; each prints

      probe: gdn_plan kind=<decode|verify> layer=<id> plan=<0|1> in_qmv=<0|1|-> out_qmv=<0|1|-> bits=<b> group=<g>

  `plan=0` means the layer falls back to the stock path. `in_qmv`/`out_qmv` say whether the
  tuned one-row kernel serves the fused in-projection and the out-projection (`0` means stock
  `quantized_matmul` on the fused operands, still one launch).
- `_qwen4_decode_plan` / `_qwen4_verify_plan` are looked up on every call; every _LOG_EVERY
  lookups, and at exit, one cumulative line:

      probe: gdn_calls t=<unix> decode_plan=<n> decode_none=<n> verify_plan=<n> verify_none=<n>

Activated only when this directory is on PYTHONPATH.
"""
import atexit
import importlib.abc
import importlib.util
import sys
import threading
import time

_TARGET = "omlx.patches.qwen35_gdn_prework"
_LOG_EVERY = 20000
_lock = threading.Lock()
counts = {"decode_plan": 0, "decode_none": 0, "verify_plan": 0, "verify_none": 0}
_layer_ids: dict[int, int] = {}


def _say(msg):
    print(f"probe: {msg}", file=sys.stderr, flush=True)


def _log():
    _say("gdn_calls t={:.0f} ".format(time.time()) + " ".join(f"{k}={v}" for k, v in counts.items()))


def _layer(module):
    return _layer_ids.setdefault(id(module), len(_layer_ids))


def _describe(kind, module, plan):
    proj = getattr(module, "in_proj_qkv", None)
    bits = getattr(proj, "bits", "-")
    group = getattr(proj, "group_size", "-")
    if plan is None:
        _say(f"gdn_plan kind={kind} layer={_layer(module)} plan=0 in_qmv=- out_qmv=- bits={bits} group={group}")
        return
    in_qmv = out_qmv = "-"
    if kind == "decode":  # decode plan tuple ends with (in_qmv, out_qmv)
        in_qmv, out_qmv = int(plan[-2] is not None), int(plan[-1] is not None)
    _say(f"gdn_plan kind={kind} layer={_layer(module)} plan=1 in_qmv={in_qmv} out_qmv={out_qmv} "
         f"bits={bits} group={group}")


def instrument(mod):
    for kind in ("decode", "verify"):
        build = getattr(mod, f"_build_qwen4_{kind}_plan")
        lookup = getattr(mod, f"_qwen4_{kind}_plan")

        def wrapped_build(module, _build=build, _kind=kind):
            plan = _build(module)
            _describe(_kind, module, plan)
            return plan

        def wrapped_lookup(module, _lookup=lookup, _kind=kind):
            plan = _lookup(module)
            with _lock:
                counts[f"{_kind}_plan" if plan is not None else f"{_kind}_none"] += 1
                due = sum(counts.values()) % _LOG_EVERY == 0
            if due:
                _log()
            return plan

        setattr(mod, f"_build_qwen4_{kind}_plan", wrapped_build)
        setattr(mod, f"_qwen4_{kind}_plan", wrapped_lookup)


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None:
            return None
        original = spec.loader.exec_module

        def exec_module(module):
            original(module)
            instrument(module)
            _say("wrapped qwen35_gdn_prework")

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Hook())
atexit.register(_log)
