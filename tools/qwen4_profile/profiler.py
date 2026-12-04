"""Synchronized per-module timing of the oMLX-vendored Qwen4 language model.

Needs mlx and an oMLX checkout. Every wrapped module call is bracketed by
``mx.eval`` of its array inputs and outputs, so the time between the two syncs
is that module's own GPU+CPU time. This serializes the pipeline: the numbers
say where time goes, not how long an unprofiled step takes. Run profiles
separately from timed runs; ``measure_overhead`` and the per-phase unprofiled
baseline quantify the perturbation.

Wrapping patches ``__call__`` on the *class* of each registered module and
dispatches on ``id(self)``, so no module object changes type (the fused
kernels test ``type(x) is nn.QuantizedLinear``, and a subclass would change the
path being measured).
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import logging
import sys
import time
from collections import defaultdict
from time import perf_counter_ns

import mlx.core as mx

from . import aggregate as agg

# Kernel entry points whose call counts say which path actually ran.
PATH_FUNCTIONS = {
    "omlx.custom_kernels.sparse_index.fast": ["qsa_indexer_scores", "qsa_topk_indices"],
    "omlx.custom_kernels.attention.fast": ["sparse_gqa_attention"],
    "mlx_vlm.models.qwen4_exp.qsa_fast": [
        "contiguous_causal_gathered_qsa",
        "contiguous_causal_gathered_qsa_decode",
        "masked_decode_sdpa",
        "batched_causal_block_selection",
    ],
    "mlx_vlm.models.qwen4_exp.qsa_nax": ["sparse_gqa_attention"],
    "mlx_vlm.models.qwen4_exp.attn_fused": ["prep_qk", "dense_sdpa_gate"],
    "mlx_vlm.models.qwen4_exp.hc_fused": ["fused_forward", "prefill_forward", "dense_forward"],
    "mlx_vlm.models.qwen4_exp.hc_prefill_nax": ["norm_inject", "down_silu", "up_tail"],
    "mlx_vlm.models.qwen4_exp.hc_projection": ["hybrid_projection"],
    "omlx.patches.qwen35_gdn_prework": [
        "qwen4_decode_prework_fused",
        "_qwen4_prefill",
        "qwen4_decode_norm_gate_fused",
    ],
}
# Branch selection inside the vendored layers (class, methods).
PATH_METHODS = {
    "mlx_vlm.models.qwen4_exp.language": {
        "Qwen4ExpAttention": [
            "_gathered_text_prefill",
            "_gathered_text_decode",
            "_gathered_batch",
            "_masked_decode",
            "_fused_forward",
            "_row_exact_gathered_verify",
            "_row_exact_masked_verify",
        ],
        "Qwen4ExpGatedResidual": ["_forward"],
    }
}
# Components the model reaches through a method instead of ``__call__``:
# (module path, class, method). The QSA indexer is only used via from_projected.
METHOD_FRAMES = {"qsa_indexer": ("mlx_vlm.models.qwen4_exp.language", "Qwen4ExpQSAIndexer",
                                 "from_projected")}
_SCAN_PREFIXES = ("mlx_vlm.models.qwen4_exp", "omlx.patches", "omlx.custom_kernels")


def _arrays(obj, depth: int = 3):
    """mx.array leaves of lists/tuples/dicts/dataclasses; cache objects are skipped."""
    if isinstance(obj, mx.array):
        yield obj
    elif depth and isinstance(obj, (list, tuple)):
        for o in obj:
            yield from _arrays(o, depth - 1)
    elif depth and isinstance(obj, dict):
        for o in obj.values():
            yield from _arrays(o, depth - 1)
    elif depth and dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _arrays(getattr(obj, f.name, None), depth - 1)


def _sync(objs) -> bool:
    """Evaluate arrays; False when called under mx.compile tracing."""
    arrs = [a for o in objs for a in _arrays(o)]
    if not arrs:
        return True
    try:
        mx.eval(*arrs)
        return True
    except Exception:
        return False


class Instrumentation:
    """Context manager: wrap registered modules, count kernel-path calls."""

    def __init__(self, root, classify=agg.classify, time_paths: bool = False,
                 scan_paths: bool = True):
        self.root = root
        self.rec: agg.Recorder | None = None
        self.registry: dict[int, tuple[str, str]] = {}
        self.registered: dict[str, str] = {}
        self._keep = []
        self.paths: dict[str, dict] = defaultdict(lambda: {"calls": 0, "ms": 0.0})
        self.sync_failures: dict[str, int] = defaultdict(int)
        self.time_paths = time_paths
        self.scan_paths = scan_paths
        self._undo: list = []
        for name, mod in root.named_modules():
            comp = classify(name)
            if comp is not None and id(mod) not in self.registry:
                self.registry[id(mod)] = (name, comp)
                self.registered[name] = comp
                self._keep.append(mod)

    # -- module wrapping -------------------------------------------------
    def _wrap_module_class(self, cls):
        orig = cls.__call__
        inst = self

        def wrapper(mod, *a, **kw):
            info = inst.registry.get(id(mod))
            rec = inst.rec
            if info is None or rec is None:
                return orig(mod, *a, **kw)
            name, comp = info
            ok = _sync((a, {k: v for k, v in kw.items() if k != "cache"}))
            rec.enter()
            t0 = perf_counter_ns()
            try:
                out = orig(mod, *a, **kw)
                ok = _sync((out,)) and ok
            finally:
                incl = perf_counter_ns() - t0
                rec.exit(name, comp, type(mod).__name__, incl)
            if not ok:
                inst.sync_failures[name] += 1
            return out

        self._install(cls, "__call__", wrapper)

    def _install(self, cls, attr, new):
        had = attr in cls.__dict__
        saved = cls.__dict__.get(attr)
        setattr(cls, attr, new)
        self._undo.append(lambda: setattr(cls, attr, saved) if had else delattr(cls, attr))

    def _wrap_method_frames(self):
        inst = self
        for comp, (modname, cname, meth) in METHOD_FRAMES.items():
            try:
                cls = getattr(importlib.import_module(modname), cname)
            except Exception:
                continue
            orig = getattr(cls, meth, None)
            if orig is None or not any(c == comp for _, c in self.registry.values()):
                continue

            def framed(mod, *a, orig=orig, **kw):
                info = inst.registry.get(id(mod))
                rec = inst.rec
                if info is None or rec is None:
                    return orig(mod, *a, **kw)
                name, comp = info
                ok = _sync((a, kw))
                rec.enter()
                t0 = perf_counter_ns()
                try:
                    out = orig(mod, *a, **kw)
                    ok = _sync((out,)) and ok
                finally:
                    rec.exit(name, comp, type(mod).__name__, perf_counter_ns() - t0)
                if not ok:
                    inst.sync_failures[name] += 1
                return out

            self._install(cls, meth, framed)

    # -- path counting ---------------------------------------------------
    def _count(self, key, fn):
        inst = self

        def counted(*a, **kw):
            rec = inst.rec
            if rec is None:
                return fn(*a, **kw)
            slot = inst.paths[key]
            slot["calls"] += 1
            if not inst.time_paths:
                return fn(*a, **kw)
            _sync((a,))
            t0 = perf_counter_ns()
            out = fn(*a, **kw)
            _sync((out,))
            slot["ms"] += (perf_counter_ns() - t0) / 1e6
            return out

        counted.__wrapped__ = fn
        return counted

    def _patch_functions(self):
        for modname, names in PATH_FUNCTIONS.items():
            try:
                mod = importlib.import_module(modname)
            except Exception:
                continue
            for name in names:
                orig = getattr(mod, name, None)
                if not callable(orig):
                    continue
                new = self._count(f"{modname.rsplit('.', 1)[-1]}.{name}", orig)
                holders = [mod] + [
                    m for k, m in list(sys.modules.items())
                    if m is not None and k.startswith(_SCAN_PREFIXES) and m is not mod
                    and getattr(m, name, None) is orig
                ]
                for h in holders:
                    setattr(h, name, new)
                    self._undo.append(lambda h=h, n=name, o=orig: setattr(h, n, o))
        for modname, classes in PATH_METHODS.items():
            try:
                mod = importlib.import_module(modname)
            except Exception:
                continue
            for cname, methods in classes.items():
                cls = getattr(mod, cname, None)
                for meth in methods:
                    orig = getattr(cls, meth, None) if cls else None
                    if orig is None or not callable(orig):
                        continue
                    key = f"{cname}.{meth}"

                    def make(orig=orig, key=key):
                        inst = self

                        def counted(s, *a, **kw):
                            if inst.rec is not None:
                                inst.paths[key]["calls"] += 1
                            return orig(s, *a, **kw)

                        return counted

                    own = meth in cls.__dict__
                    cls_saved = cls.__dict__.get(meth)
                    setattr(cls, meth, make())
                    self._undo.append(
                        lambda cls=cls, meth=meth, own=own, saved=cls_saved:
                        setattr(cls, meth, saved) if own else delattr(cls, meth)
                    )

    def __enter__(self):
        for cls in {type(m) for m in self._keep}:
            self._wrap_module_class(cls)
        self._wrap_method_frames()
        if self.scan_paths:
            self._patch_functions()
        return self

    def __exit__(self, *exc):
        for undo in reversed(self._undo):
            with contextlib.suppress(Exception):
                undo()
        self._undo.clear()
        self.rec = None

    # -- one profiled phase ------------------------------------------------
    def profile(self, fn, passes: int, tokens_per_pass: int, scope=None) -> dict:
        rec = agg.Recorder()
        self.paths.clear()
        self.sync_failures.clear()
        self.rec = rec
        try:
            for i in range(passes):
                fn(i)
        finally:
            self.rec = None
        out = agg.summarize(rec, passes, self.registered, tokens_per_pass, scope)
        out["wrapped_calls"] = sum(s.calls for s in rec.by_module.values())
        out["paths"] = {k: {"calls_per_pass": v["calls"] / passes,
                            **({"ms_per_pass": v["ms"] / passes} if self.time_paths else {})}
                        for k, v in sorted(self.paths.items())}
        if self.sync_failures:
            out["untimed_under_compile"] = dict(self.sync_failures)
        out["per_layer_excl_ms_per_pass"] = _per_layer(rec, passes)
        return out


def _per_layer(rec: agg.Recorder, passes: int) -> dict:
    out: dict[str, dict] = defaultdict(dict)
    for (layer, comp), ns in sorted(rec.by_layer.items()):
        out[str(layer)][comp] = round(ns / passes / 1e6, 4)
    return dict(out)


def measure_overhead(n: int = 300) -> dict:
    """Cost of the wrapper itself: identity module, and a bare eval round trip."""
    import mlx.nn as nn

    class _Identity(nn.Module):
        def __call__(self, x):
            return x

    x = mx.ones((8, 8))
    mx.eval(x)
    mod = _Identity()

    def loop(f):
        t0 = perf_counter_ns()
        for _ in range(n):
            f()
        return (perf_counter_ns() - t0) / n / 1e3

    plain = loop(lambda: mod(x))
    with Instrumentation(mod, classify=lambda name: "total" if name == "" else None,
                         scan_paths=False) as inst:
        inst.rec = agg.Recorder()
        wrapped = loop(lambda: mod(x))
        inst.rec = None
    floor = loop(lambda: mx.eval(x + 1))
    return {
        "calls_measured": n,
        "identity_wrapper_us_per_call": wrapped - plain,
        "eval_roundtrip_floor_us": floor,
        "note": "per wrapped call: identity wrapper cost; an eval round trip is the lower bound "
                "for the extra pipeline serialization a real module call pays at its exit sync",
    }


def environment() -> dict:
    env = {"mlx_version": getattr(mx, "__version__", None)}
    try:
        info = mx.device_info()
        env["device"] = {k: info[k] for k in ("device_name", "architecture", "memory_size") if k in info}
    except Exception as e:
        env["device_error"] = type(e).__name__
    for label, fn in (
        ("native_kernel_status", lambda: importlib.import_module("omlx.custom_kernels").native_kernel_status()),
        ("nax_available", lambda: importlib.import_module("omlx.custom_kernels.nax").is_nax_available()),
        ("hc_fused_enabled", lambda: importlib.import_module("mlx_vlm.models.qwen4_exp.hc_fused").enabled()),
        ("attn_fused_rows_available",
         lambda: importlib.import_module("mlx_vlm.models.qwen4_exp.attn_fused").rows_available()),
    ):
        try:
            env[label] = fn()
        except Exception as e:
            env[label] = f"unavailable: {type(e).__name__}"
    return env


class _LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record):
        msg = record.getMessage()
        if ("Qwen4" in msg or "qwen4" in msg or "kernel" in msg.lower()) and msg not in self.lines:
            self.lines.append(msg[:300])


@contextlib.contextmanager
def capture_logs():
    h = _LogCapture()
    names = ("omlx", "mlx_vlm")
    old = [(logging.getLogger(n), logging.getLogger(n).level) for n in names]
    for lg, _ in old:
        lg.addHandler(h)
        if lg.level == logging.NOTSET or lg.level > logging.INFO:
            lg.setLevel(logging.INFO)
    try:
        yield h
    finally:
        for lg, lvl in old:
            lg.removeHandler(h)
            lg.setLevel(lvl)


class Deadline:
    def __init__(self, seconds: float | None):
        self.t_end = None if not seconds else time.monotonic() + seconds

    def expired(self) -> bool:
        return self.t_end is not None and time.monotonic() > self.t_end


def run_profile(lm, *, contexts, chunk, decode_steps, warmup, vocab, seed=0, mtp=False,
                time_paths=False, max_seconds=None, capture_path=None, warm_prefill=True) -> dict:
    """Prefill to each context (chunked), profile the last chunk, then decode steps."""
    import numpy as np

    rng = np.random.default_rng(seed)
    deadline = Deadline(max_seconds)
    cache = lm.make_cache()
    pos = 0
    unprofiled_chunks: list[dict] = []
    phases: list[dict] = []
    truncated = False

    def toks(n):
        return mx.array(rng.integers(4, max(5, vocab - 4), size=(1, n)), dtype=mx.int32)

    def forward(n):
        out = lm(toks(n), cache=cache)
        mx.eval(out.logits)
        return out

    overhead = measure_overhead()
    main_scope = {c for c in set(agg_components(lm)) if not c.startswith("mtp_")}
    if warm_prefill:
        # First call of a kernel specialization compiles it; keep that out of the profile.
        mx.eval(lm(toks(min(chunk, max(contexts))), cache=lm.make_cache()).logits)
    with capture_logs() as logs, Instrumentation(lm, time_paths=time_paths) as inst:
        for ctx in sorted(contexts):
            while pos < ctx - chunk and not truncated:
                n = min(chunk, ctx - chunk - pos)
                t0 = perf_counter_ns()
                forward(n)
                unprofiled_chunks.append({"tokens": n, "offset": pos,
                                          "ms": (perf_counter_ns() - t0) / 1e6})
                pos += n
                truncated = deadline.expired()
            if truncated:
                break
            n = ctx - pos
            if n > 0:
                phase = inst.profile(lambda i, n=n: forward(n), 1, n, scope=main_scope)
                phase.update(name=f"prefill_chunk@{ctx}", kind="prefill", context=ctx,
                             offset=pos, unprofiled_same_size_chunks_ms=[
                                 c["ms"] for c in unprofiled_chunks if c["tokens"] == n][-3:])
                phases.append(phase)
                pos += n
            for _ in range(warmup):
                forward(1)
                pos += 1
            t0 = perf_counter_ns()
            for _ in range(decode_steps):
                forward(1)
            base_ms = (perf_counter_ns() - t0) / 1e6 / decode_steps
            pos += decode_steps
            if capture_path and not phases_captured(phases):
                start_capture(capture_path)
            phase = inst.profile(lambda i: forward(1), decode_steps, 1, scope=main_scope)
            if capture_path and not phases_captured(phases):
                stop_capture()
                phase["metal_capture"] = "captured the profiled decode steps"
            pos += decode_steps
            phase.update(name=f"decode@{ctx}", kind="decode", context=ctx, offset=pos,
                         unprofiled_ms_per_step=base_ms,
                         measured_overhead_ratio=phase["wall_ms_per_pass"] / base_ms if base_ms else None,
                         estimated_wrapper_overhead_ms_per_pass=(
                             phase["wrapped_calls"] / decode_steps
                             * (overhead["identity_wrapper_us_per_call"]) / 1e3))
            phases.append(phase)
            if mtp and lm.get_mtp_module() is not None:
                phases.append(_profile_mtp(lm, inst, forward, cache, vocab, decode_steps, ctx))
            truncated = deadline.expired()
    return {"phases": phases, "overhead": overhead, "log_lines": logs.lines[:60],
            "truncated_by_deadline": truncated, "final_offset": pos}


def agg_components(lm):
    return {agg.classify(n) for n, _ in lm.named_modules()} - {None}


def phases_captured(phases) -> bool:
    return any("metal_capture" in p for p in phases)


def start_capture(path):
    mx.metal.start_capture(path)


def stop_capture():
    mx.metal.stop_capture()


def _profile_mtp(lm, inst, forward, cache, vocab, steps, ctx) -> dict:
    """One MTP draft token per pass from the backbone's last hidden state."""
    try:
        out = lm(mx.array([[5]], dtype=mx.int32), cache=cache, return_hidden=True)
        mx.eval(out.logits)
        hidden = out.hidden_states[0]
        nxt = mx.argmax(out.logits[:, -1:, :], axis=-1).astype(mx.int32)
        mtp_cache = lm.make_mtp_cache()
        lm.mtp_forward(hidden, nxt, mtp_cache)  # warmup / compile

        lambda_scope = {c for c in set(inst.registered.values()) if c.startswith('mtp_')} | {'mtp_head', 'embedding', 'lm_head'}

        def one(i):
            mx.eval(lm.mtp_forward(hidden, nxt, mtp_cache))

        phase = inst.profile(one, steps, 1, scope=lambda_scope)
        phase.update(name=f"mtp_draft@{ctx}", kind="mtp_draft", context=ctx)
        return phase
    except Exception as e:  # report, do not fail the run
        return {"name": f"mtp_draft@{ctx}", "kind": "mtp_draft", "context": ctx,
                "error": f"{type(e).__name__}: {str(e)[:200]}"}
