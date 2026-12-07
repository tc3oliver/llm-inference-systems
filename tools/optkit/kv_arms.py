"""Run the KV-cache quantization arms of research-threads/qwen4-compression/kv-state-quant.md.

    uv run python -m tools.optkit.kv_arms --model-dir DIR --out-dir OUT [--rounds 3] [--needle-n 20]

One model, one server start; arms differ only in per-model KV settings. One harness.run config holds every
(round, arm, length) cell, the arm order rotated each round, so a round is matched in time and a settings
change reloads the model. Needle retrieval runs once per arm after the timing, on the arm's settings.
Needs the OMLX_* env of harness/settings.py and the research port; refuses port 8000 and a non-empty out dir.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import threading
import time

import yaml

from harness import server as server_mod
from harness import settings as settings_mod
from tools.optkit.compare import PROD_PORT, rotation

# Every key is named in every arm: oMLX merges a settings PUT into the stored settings, so an omitted key
# would leak the previous arm's value.
BASE = {"trust_remote_code": True, "mtp_enabled": False, "mtp_fixed_depth": None,
        "mtp_adaptive_max_depth": None, "specprefill_enabled": False}


def _kv(enabled: bool, scheme: str, bits: float, skip_last: bool) -> dict:
    return {**BASE, "turboquant_kv_enabled": enabled, "turboquant_kv_scheme": scheme,
            "turboquant_kv_bits": bits, "turboquant_skip_last": skip_last}


ARMS = {
    "off": _kv(False, "turboquant", 4, True),
    "affine8": _kv(True, "affine8", 8, True),
    "affine4": _kv(True, "affine4", 4, True),
    "affine4-all": _kv(True, "affine4", 4, False),
    "turboquant4": _kv(True, "turboquant", 4, True),
}
LENGTHS = (32768, 65536)
INSTRUCTION = "Continue the module above. Write three more functions in the same style, each with a one-line docstring. Output code only."


class MemSampler(threading.Thread):
    """Samples system-wide wired plus compressor memory (GB) once per interval into a jsonl file, so a cell's
    peak can be read against the level just before it. System-wide, not per process: other processes add noise."""

    def __init__(self, path, read_fn, interval: float = 1.0):
        super().__init__(daemon=True)
        self.path, self.read_fn, self.interval, self._stop_evt = path, read_fn, interval, threading.Event()

    def run(self):
        with open(self.path, "a") as fh:
            while not self._stop_evt.is_set():
                fh.write(json.dumps({"t": time.time(), "wired_plus_compressor_gb": self.read_fn()}) + "\n")
                fh.flush()
                self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join()


def build_config(model: str, rounds: int, max_tokens: int = 128, arms: dict | None = None,
                 lengths: tuple[int, ...] = LENGTHS) -> dict:
    arms = arms or ARMS
    cells = []
    for r in range(rounds):
        for arm in rotation(list(arms), r):
            for n in lengths:
                cells.append({
                    "name": f"{arm}/{n // 1024}k", "settings": arms[arm], "cache_clear": True,
                    "repeats": 1, "repeat_offset": r, "record_output": True,  # sidecar outside the repository; the grader reads the first differing token from it
                    
                    "workload": {"prompt_tokens": n, "kind": "code", "seed": 453, "instruction": INSTRUCTION}})
    return {"exp": "qwen4-kv-state-quant", "model": model, "reload_on_change": True,
            "defaults": {"endpoint": "openai", "max_tokens": max_tokens, "temperature": 0,
                         "chat_template_kwargs": {"enable_thinking": False}, "seed": 7, "warmup": 1,
                         "sample_memory": True},
            "cells": cells}


def main(argv: list[str] | None = None, run=subprocess.run) -> int:
    p = argparse.ArgumentParser(prog="tools.optkit.kv_arms", description=__doc__)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    p.add_argument("--needle-lengths", type=int, nargs="+", default=None,
                   help="evals target lengths (the eval undercounts tokens by about 1.73x); default: --lengths")
    p.add_argument("--eval-tasks", default="needle", help="evals.run tasks per arm, after timing")
    p.add_argument("--needle-n", type=int, default=20, help="samples per eval task; 0 skips the evals")
    p.add_argument("--server-env", nargs="*", default=[], metavar="KEY=VALUE", help="passed to harness.server start --env")
    a = p.parse_args(argv)
    model_dir, out = pathlib.Path(a.model_dir), pathlib.Path(a.out_dir)
    cfg = settings_mod.load(model=model_dir.name)
    if cfg.port == PROD_PORT:
        raise SystemExit("refusing port 8000: this runner uses the research port")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; use a fresh --out-dir")
    out.mkdir(parents=True, exist_ok=True)
    # One harness.run per length, so a failure at the longest length keeps the shorter ones.
    confs = []
    for n in a.lengths:
        conf = out / f"config-{n}.yaml"
        conf.write_text(yaml.safe_dump(build_config(model_dir.name, a.rounds, a.max_tokens, {k: ARMS[k] for k in a.arms}, (n,)), sort_keys=False))
        confs.append(conf)
    py = [sys.executable, "-m"]
    run([*py, "harness.server", "stop"], check=False)
    env_args = [x for kv in a.server_env for x in ("--env", kv)]
    run([*py, "harness.server", "start", *env_args], check=True)
    try:
        sampler = MemSampler(out / "mem-samples.jsonl", server_mod.wired_plus_compressor_gb)
        sampler.start()
        try:
            for conf in confs:
                done = run([*py, "harness.run", "--config", str(conf), "--out", str(out / "raw.jsonl")], check=False)
                if getattr(done, "returncode", 0):
                    print(f"harness.run failed for {conf.name}; later lengths still run", file=sys.stderr)
        finally:
            sampler.stop()
        for arm, values in ({k: ARMS[k] for k in a.arms}.items() if a.needle_n else ()):
            server_mod.apply_settings(cfg, values, model=model_dir.name)
            server_mod.reload_model(cfg, model=model_dir.name)
            run([*py, "evals.run", "--base-url", cfg.url + "/v1", "--model", model_dir.name, "--tasks", a.eval_tasks,
                 "--n", str(a.needle_n), "--needle-n", str(a.needle_n), "--needle-lengths", ",".join(map(str, a.needle_lengths or a.lengths)),
                 "--no-thinking", "--out", str(out / f"evals-{arm}.jsonl")], check=False)
    finally:
        run([*py, "harness.server", "stop"], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
