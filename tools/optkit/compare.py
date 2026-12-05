"""Compare a candidate model dir against a baseline: size, memory, speed, quality.

    uv run python -m tools.optkit.compare --baseline DIR --candidate DIR --out-dir OUT \
        [--rounds 3] [--prompt-tokens 1024] [--kl-cache DIR] [--eval-tasks gsm8k --eval-n 20]

Orchestrates existing pieces: harness.server (start/stop, research port, never 8000),
harness.run (speed, peak RSS), tools.quant_kl score (KL vs BF16 and top-1 agreement) and
evals.run (task score). Speed rounds are matched in time: each round runs every arm once,
and the arm order rotates by one per round. Needs the OMLX_* env of harness/settings.py;
both model dirs must share a parent (OMLX_MODEL_DIR). An unmeasured metric is null.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

import yaml

from harness import schema
from harness import settings as settings_mod
from harness.run import append_run

EXP = "optkit-compare"
PROD_PORT = 8000


def rotation(arms: list[str], round_: int) -> list[str]:
    """Arm order for one round: the list rotated left by `round_`."""
    k = round_ % len(arms)
    return arms[k:] + arms[:k]


def stored_bytes(model_dir: pathlib.Path) -> int | None:
    sizes = [p.stat().st_size for p in pathlib.Path(model_dir).glob("*.safetensors")]
    return sum(sizes) if sizes else None


def round_config(model: str, round_: int, prompt_tokens: int, max_tokens: int) -> dict:
    """A one-cell harness.run config; repeat_offset numbers the repeat by round."""
    return {
        "exp": EXP, "model": model, "reload_on_change": False,
        "defaults": {"endpoint": "openai", "max_tokens": max_tokens, "temperature": 0,
                     "chat_template_kwargs": {"enable_thinking": False}, "seed": 7,
                     "warmup": 1, "record_output": False, "sample_memory": True},
        "cells": [{"name": model, "workload": {"prompt_tokens": prompt_tokens, "kind": "code", "seed": 452},
                   "cache_clear": True, "repeats": 1, "repeat_offset": round_}],
    }


def _median(rows: list[dict], *path: str) -> float | None:
    vals = []
    for r in rows:
        v = r
        for k in path:
            v = v.get(k) if isinstance(v, dict) else None
        if v is not None:
            vals.append(v)
    return statistics.median(vals) if vals else None


def read_jsonl(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def assemble_record(arm: str, model_dir: pathlib.Path, runs: list[dict], size: int | None,
                    kl: dict | None, evals: dict | None, order: list[list[str]],
                    revision: str | None = None) -> dict:
    """One schema-valid summary record for an arm. Anything not measured stays null."""
    rec = schema.blank_run()
    prefill = [r["prompt_tokens"] / r["prefill_s"] for r in runs
               if r.get("prompt_tokens") and r.get("prefill_s")]
    rss = [r["peak_rss_gb"] for r in runs if r.get("peak_rss_gb") is not None]
    rec.update(
        run_id=f"{EXP}/{arm}/summary", exp=EXP, cell=arm, repeat=0,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        model_id=arm, model_revision=revision,
        prompt_tokens=_median(runs, "prompt_tokens"), output_tokens=_median(runs, "output_tokens"),
        ttft_s=_median(runs, "ttft_s"), prefill_s=_median(runs, "prefill_s"),
        decode_s=_median(runs, "decode_s"), decode_tps=_median(runs, "decode_tps"),
        peak_rss_gb=max(rss) if rss else None,
    )
    for k in ("prompt_tokens", "output_tokens"):
        rec[k] = None if rec[k] is None else int(rec[k])
    rec["server_timing"]["prompt_tps"] = statistics.median(prefill) if prefill else None
    rec["correctness"]["top1_agree"] = kl.get("top1_agreement") if kl else None
    rec["notes"] = json.dumps({
        "stored_bytes": size, "kl_mean_vs_bf16": kl.get("kl_mean") if kl else None,
        "eval": evals, "rounds": len(runs), "order": order, "model_dir": model_dir.name}, sort_keys=True)
    schema.validate_run(rec)
    return rec


def _run(cmd: list[str], env: dict | None = None, check: bool = True):
    return subprocess.run(cmd, env={**os.environ, **(env or {})}, check=check)


def _py(*mod_args: str) -> list[str]:
    return [sys.executable, "-m", *mod_args]


def compare(arms: dict[str, pathlib.Path], out_dir: pathlib.Path, rounds: int, prompt_tokens: int,
            max_tokens: int, kl_cache: str | None, eval_tasks: str | None, eval_n: int,
            run=_run) -> list[dict]:
    names = list(arms)
    parents = {p.parent for p in arms.values()}  # not resolved: symlinked arms may live elsewhere
    if len(parents) != 1:
        raise SystemExit("both model dirs must share a parent directory (OMLX_MODEL_DIR); symlink them into one dir")
    base_env = {"OMLX_MODEL_DIR": str(parents.pop())}
    cfg = settings_mod.load()
    if cfg.port == PROD_PORT:
        raise SystemExit("refusing port 8000: this runner uses the research port")
    if out_dir.exists() and any(out_dir.iterdir()):  # raw files append, so reuse would mix sessions
        raise SystemExit(f"{out_dir} is not empty; use a fresh --out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    order: list[list[str]] = []
    evals: dict[str, dict | None] = {n: None for n in names}
    kl: dict[str, dict | None] = {n: None for n in names}

    with tempfile.TemporaryDirectory() as tmp:
        for r in range(rounds):
            order.append(rotation(names, r))
            for name in order[-1]:
                env = {**base_env, "MODEL": name}
                run(_py("harness.server", "stop"), env, check=False)
                run(_py("harness.server", "start"), env)
                try:
                    conf = pathlib.Path(tmp) / f"{name}-r{r}.yaml"
                    conf.write_text(yaml.safe_dump(round_config(name, r, prompt_tokens, max_tokens), sort_keys=False))
                    run(_py("harness.run", "--config", str(conf), "--out", str(out_dir / f"raw-{name}.jsonl")), env)
                    if r == 0 and eval_tasks:
                        ev = out_dir / f"evals-{name}.jsonl"
                        run(_py("evals.run", "--base-url", cfg.url, "--model", name, "--tasks", eval_tasks,
                                "--n", str(eval_n), "--no-thinking", "--out", str(ev)), env, check=False)
                        evals[name] = {x["task"]: x["score"] for x in read_jsonl(ev) if x.get("kind") == "summary"} or None
                finally:
                    run(_py("harness.server", "stop"), env, check=False)

    if kl_cache:  # in-process scoring loads the model itself, so the server is stopped
        for name in names:
            out = out_dir / f"kl-{name}.jsonl"
            run(_py("tools.quant_kl", "score", "--cache", kl_cache, "--model", str(arms[name]), "--out", str(out)), base_env, check=False)
            kl[name] = next((x for x in read_jsonl(out) if x.get("category") == "all"), None)

    records = []
    for name in names:
        runs = [x for x in read_jsonl(out_dir / f"raw-{name}.jsonl") if not x.get("run_id", "").endswith("/summary")]
        rec = assemble_record(name, arms[name], runs, stored_bytes(arms[name]), kl[name], evals[name], order)
        append_run(out_dir / "compare.jsonl", rec)
        records.append(rec)
    return records


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tools.optkit.compare", description=__doc__)
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--prompt-tokens", type=int, default=1024)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--kl-cache", default=None, help="quant_kl reference cache; omit to leave KL null")
    p.add_argument("--eval-tasks", default=None, help="evals.run task list; omit to leave the score null")
    p.add_argument("--eval-n", type=int, default=20)
    a = p.parse_args(argv)
    arms = {pathlib.Path(a.baseline).name: pathlib.Path(a.baseline),
            pathlib.Path(a.candidate).name: pathlib.Path(a.candidate)}
    if len(arms) != 2:
        p.error("baseline and candidate dirs must have different names")
    recs = compare(arms, pathlib.Path(a.out_dir), a.rounds, a.prompt_tokens, a.max_tokens,
                   a.kl_cache, a.eval_tasks, a.eval_n)
    for r in recs:
        print(r["cell"], r["notes"], "decode_tps", r["decode_tps"], "peak_rss_gb", r["peak_rss_gb"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
