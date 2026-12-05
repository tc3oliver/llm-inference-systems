"""Dispatch probe: count which path serves each hyper-connection (HC) call, without changing any result.

On import of the vendored qwen4_exp `hc_fused` and `language` modules it wraps the three fused entry points and
`Qwen4ExpGatedResidual.__call__` and `_forward`. Every _LOG_EVERY outermost HC calls it prints one cumulative line
to stderr, and one more at exit:

    probe: hc_fused t=<unix> calls=<n> fused=<n> prefill=<n> dense=<n> fallback=<n> eager_forward=<n>

`fused`, `prefill` and `dense` count calls where that entry point returned a result (a None return is a refusal and
falls through). `fallback` is outermost calls no fused entry point served, so the compiled and eager `_forward` paths
together; `eager_forward` is how often `_forward` itself ran (a compiled `_forward` only runs it at trace time).
Counts are Python-level dispatches: inside an mx.compile'd outer function they count traces, not executions.
Activated only when this directory is on PYTHONPATH.
"""
import atexit
import importlib.abc
import importlib.util
import sys
import threading
import time

_LOG_EVERY = 2000
_ENTRY_POINTS = ("fused_forward", "prefill_forward", "dense_forward")
_state = threading.local()
counts = {"calls": 0, "fused": 0, "prefill": 0, "dense": 0, "fallback": 0, "eager_forward": 0}
_lock = threading.Lock()


def _log():
    c = counts
    print(
        f"probe: hc_fused t={time.time():.0f} calls={c['calls']} fused={c['fused']} prefill={c['prefill']} "
        f"dense={c['dense']} fallback={c['fallback']} eager_forward={c['eager_forward']}",
        file=sys.stderr, flush=True,
    )


def instrument_hc_fused(module):
    for name in _ENTRY_POINTS:
        original = getattr(module, name)
        key = name.split("_")[0]

        def wrapper(*args, _original=original, _key=key, **kwargs):
            result = _original(*args, **kwargs)
            if result is not None:
                with _lock:
                    counts[_key] += 1
                _state.served = True
            return result

        setattr(module, name, wrapper)


def instrument_language(module):
    cls = module.Qwen4ExpGatedResidual
    call, forward = cls.__call__, cls._forward

    def wrapped_call(self, *args, **kwargs):
        depth = getattr(_state, "depth", 0)
        if depth == 0:
            _state.served = False
        _state.depth = depth + 1
        try:
            return call(self, *args, **kwargs)
        finally:
            _state.depth = depth
            if depth == 0:
                with _lock:
                    counts["calls"] += 1
                    if not _state.served:
                        counts["fallback"] += 1
                    due = counts["calls"] % _LOG_EVERY == 0
                if due:
                    _log()

    def wrapped_forward(self, *args, **kwargs):
        with _lock:
            counts["eager_forward"] += 1
        return forward(self, *args, **kwargs)

    cls.__call__ = wrapped_call
    cls._forward = wrapped_forward


_TARGETS = {"hc_fused": instrument_hc_fused, "language": instrument_language}


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        parts = name.rsplit(".", 2)
        if len(parts) != 3 or parts[1] != "qwen4_exp" or parts[2] not in _TARGETS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None:
            return None
        loader, instrument = spec.loader, _TARGETS[parts[2]]
        original = loader.exec_module

        def exec_module(module):
            original(module)
            instrument(module)
            print(f"probe: wrapped {parts[2]}", file=sys.stderr, flush=True)

        loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Hook())
atexit.register(_log)
