"""profile command. Needs mlx and an oMLX checkout (OMLX_SRC if not importable).

  python -m tools.qwen4_profile --tiny --out tiny.json
  python -m tools.qwen4_profile --checkpoint DIR --allow-real-model --contexts 1024,8192

The real-checkpoint path is refused without --allow-real-model so a stray run
cannot load a 35 GB model next to a timed benchmark.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def _parse(argv):
    p = argparse.ArgumentParser(prog="qwen4_profile", description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tiny", action="store_true", help="random tiny Qwen4 (seconds)")
    src.add_argument("--checkpoint", type=Path, help="MLX Qwen4 checkpoint directory")
    p.add_argument("--allow-real-model", action="store_true")
    p.add_argument("--contexts", default=None, help="comma list; default 64,256 (tiny) / 1024,8192,32768")
    p.add_argument("--chunk", type=int, default=None, help="prefill chunk tokens (default 64 tiny / 2048)")
    p.add_argument("--decode-steps", type=int, default=8)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--layers", type=int, default=4, help="tiny only")
    p.add_argument("--mtp", action="store_true", help="also time one MTP draft pass per context")
    p.add_argument("--ple-mode", choices=["resident", "mmap"], default="resident",
                   help="real checkpoint only; recorded in the output")
    p.add_argument("--time-paths", action="store_true",
                   help="also sync-time kernel entry points (adds syncs inside modules)")
    p.add_argument("--max-seconds", type=float, default=110.0,
                   help="stop between steps after this long (default under the 2-minute rule)")
    p.add_argument("--metal-capture", type=Path, default=None,
                   help="write a .gputrace of the first profiled decode phase; re-execs with "
                        "MTL_CAPTURE_ENABLED=1")
    p.add_argument("--label", default=None)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def load_checkpoint(path: Path, ple_mode: str, mtp: bool):
    """Load through the oMLX path (PLE/MTP runtime bound before construction)."""
    from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
    from omlx.patches.mlx_vlm_qwen4_exp_compat.ple_load_resources import ple_load_resources
    from mlx_vlm.utils import load

    config = json.loads((path / "config.json").read_text())
    # oQh (Hadamard) tensors need load_weights wrapped to swap in oQh modules first;
    # a no-op for affine checkpoints.
    from omlx.oqh import loading as oqh_loading

    oqh_loading.require_native(config)
    oqh_loading.install_load_hook()
    configure_qwen4_exp_runtime(str(path), mode=ple_mode, mtp_enabled=mtp)
    with _force_qwen4_exp_sanitize_on_load(path), ple_load_resources():
        model, _ = load(str(path), lazy=True, trust_remote_code=True)
    mx_params = model.parameters()
    import mlx.core as mx

    mx.eval(mx_params)
    return model.language_model, config


def main(argv=None):
    a = _parse(argv)
    if a.metal_capture and os.environ.get("MTL_CAPTURE_ENABLED") != "1":
        os.environ["MTL_CAPTURE_ENABLED"] = "1"  # must be set before Metal initialises
        os.execv(sys.executable, [sys.executable, "-m", "tools.qwen4_profile", *(argv or sys.argv[1:])])
    if a.checkpoint and not a.allow_real_model:
        sys.exit("refusing to load a real checkpoint without --allow-real-model")
    if os.environ.get("OMLX_SRC"):
        sys.path.insert(0, os.environ["OMLX_SRC"])

    from . import profiler

    if a.tiny:
        from . import tiny

        lm, cfg = tiny.build(layers=a.layers, with_mtp=a.mtp)
        model_info = {"source": "tiny-random", "layers": a.layers}
        vocab = cfg.text_config.vocab_size
        contexts = [int(x) for x in (a.contexts or "64,256").split(",")]
        chunk = a.chunk or 64
    else:
        lm, raw = load_checkpoint(a.checkpoint, a.ple_mode, a.mtp)
        text = raw["text_config"]
        # Directory name only: absolute paths do not belong in published output.
        model_info = {"source": a.checkpoint.name, "layers": text["num_hidden_layers"],
                      "ple_mode": a.ple_mode, "mtp_requested": a.mtp,
                      "quantization_default": {k: raw.get("quantization", {}).get(k)
                                               for k in ("bits", "group_size", "mode")}}
        vocab = text["vocab_size"]
        contexts = [int(x) for x in (a.contexts or "1024,8192,32768").split(",")]
        chunk = a.chunk or 2048

    types = [("gdn" if l.is_linear else "qsa") for l in lm.model.layers]
    model_info["layer_types"] = {t: types.count(t) for t in ("gdn", "qsa")}
    model_info["has_mtp_module"] = lm.get_mtp_module() is not None
    result = profiler.run_profile(
        lm, contexts=contexts, chunk=chunk, decode_steps=a.decode_steps, warmup=a.warmup,
        vocab=vocab, mtp=a.mtp, time_paths=a.time_paths, max_seconds=a.max_seconds,
        capture_path=str(a.metal_capture) if a.metal_capture else None)
    doc = {
        "schema": "qwen4-profile/1",
        "label": a.label,
        "model": model_info,
        "environment": profiler.environment(),
        "method": {
            "timing": "mx.eval of array inputs and outputs around every wrapped module call; "
                      "serializes the pipeline; use for attribution, not for step latency",
            "exclusive": "inclusive minus directly wrapped children; sums to the root",
            "prefill_phase": "one chunk ending at the context; first-call kernel compile excluded by a throwaway warm-up",
            "synthetic_tokens": "random ids, seeded; not a workload",
        },
        **result,
    }
    text = json.dumps(doc, indent=1)
    if a.out:
        a.out.write_text(text)
    else:
        print(text)
