"""CLI: uv run python -m evals.run --base-url URL --model NAME --tasks gsm8k,tools --n 50 --out scores.jsonl"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

from . import tasks as T
from . import common
from .common import DEFAULT_CACHE, Client, wilson


def summarize(name: str, samples: list[dict]) -> dict:
    scores = [s["score"] for s in samples if s.get("score") is not None]
    n = len(scores)
    mean = sum(scores) / n if n else None
    if name in T.PROPORTION:
        lo, hi = wilson(sum(scores), n)
        method = "wilson"
    elif n > 1:
        sd = math.sqrt(sum((x - mean) ** 2 for x in scores) / (n - 1))
        lo, hi, method = mean - 1.96 * sd / math.sqrt(n), mean + 1.96 * sd / math.sqrt(n), "normal"
    else:
        lo = hi = method = None
    klds = [s["kld"] for s in samples if s.get("kld") is not None]
    return {"n": n, "score": mean, "ci_low": lo, "ci_high": hi, "ci_method": method,
            "kld_mean": sum(klds) / len(klds) if klds else None}


def main(argv=None, transport=None) -> int:
    p = argparse.ArgumentParser(prog="evals.run")
    p.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL"), required=not os.environ.get("EVAL_BASE_URL"))
    p.add_argument("--model", default=os.environ.get("EVAL_MODEL"), required=not os.environ.get("EVAL_MODEL"))
    p.add_argument("--api-key", default=os.environ.get("EVAL_API_KEY"))
    p.add_argument("--revision", default=None, help="model revision label, recorded only")
    p.add_argument("--tasks", default="gsm8k,humaneval,tools,needle")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--needle-n", type=int, default=20, help="samples per needle length (long prompts are slow)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--no-thinking", action="store_true", help="enable_thinking=false via chat_template_kwargs")
    p.add_argument("--needle-lengths", default="8192", help="comma list of target token counts, e.g. 8192,32768")
    p.add_argument("--ref-dir", default=None, help="ppl task: store/read reference top-k logprobs here (outside the repo)")
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    p.add_argument("--shard", default=None, help="I/K: run items I, I+K, ... of each task, so a long task can be resumed in pieces")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    common.SHARD = tuple(int(x) for x in a.shard.split("/")) if a.shard else None

    names = [t for t in a.tasks.split(",") if t]
    unknown = set(names) - set(T.TASKS)
    if unknown:
        p.error(f"unknown tasks: {sorted(unknown)}")
    client = Client(a.base_url, a.model, a.api_key, a.temperature, a.max_tokens, a.seed,
                    a.no_thinking, transport=transport)
    meta = {"model": a.model, "revision": a.revision, "settings": client.settings(),
            "runtime": {"endpoint": client.runtime_info(), "python": platform.python_version(),
                        "client_platform": platform.system()}}
    opts = {"cache": Path(a.cache_dir), "ref_dir": a.ref_dir,
            "lengths": tuple(int(x) for x in a.needle_lengths.split(","))}
    status = 0
    with open(a.out, "a") as f:
        for name in names:
            t0 = time.time()
            samples, err = [], None
            n = a.needle_n if name == "needle" else a.n
            try:
                for s in T.TASKS[name](client, n, a.seed, **opts):
                    # Written as each sample completes so a long task is visible and survives a kill.
                    f.write(json.dumps({"kind": "sample", "task": name, "i": len(samples), **s, **meta}) + "\n")
                    f.flush()
                    samples.append(s)
                    print(f"[{name}] {len(samples)} done, last score {s.get('score')}", file=sys.stderr, flush=True)
            except Exception as e:  # noqa: BLE001 - one task failing must not lose the others
                err, status = f"{type(e).__name__}: {e}"[:200], 1
            f.write(json.dumps({"kind": "summary", "task": name, "error": err,
                                "wall_s": round(time.time() - t0, 1),
                                **summarize(name, samples), **meta}) + "\n")
            f.flush()
    return status


if __name__ == "__main__":
    sys.exit(main())
