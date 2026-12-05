"""Grade config 12, the context sweep, by the rule predeclared in qsa-long-decode.md.

    uv run python research-threads/qwen4-mac/scripts/grade/context_sweep.py data/raw/context-sweep/

Per model: a 1.5K row is valid only if prompt + output tokens <= 2048, a 2.5K row only if
prompt tokens >= 2052 (the gathered arm engages once (offset + 1) // 4 > 512). The step is
median 1.5K decode over median 2.5K decode, minus 1. It counts as a step if it is >= 3% and
larger than the 2.5K-to-4K drop; with no valid 4K row there is no answer. The verdict
without round 0 is a diagnostic, not part of the predeclared rule.
"""
from __future__ import annotations

import json
import pathlib
import statistics
import sys

BUDGET = 2048
GATHERED_FROM = 2052
STEP_MIN = 0.03


def load(path) -> list[dict]:
    paths = sorted(pathlib.Path(path).glob("*.jsonl")) if pathlib.Path(path).is_dir() else [pathlib.Path(path)]
    return [json.loads(line) for p in paths for line in p.open() if line.strip()]


def _length(row) -> str:
    return row["cell"].split("/")[0]


def _valid(row) -> bool:
    if row.get("decode_tps") is None or row.get("prompt_tokens") is None:
        return False
    length = _length(row)
    if length == "1.5k":
        return row.get("output_tokens") is not None and row["prompt_tokens"] + row["output_tokens"] <= BUDGET
    if length == "2.5k":
        return row["prompt_tokens"] >= GATHERED_FROM
    return True


def grade_model(rows: list[dict]) -> dict:
    """Medians per length, the step, the 2.5K-to-4K drop and the verdict for one model."""
    by_len: dict[str, list[float]] = {}
    invalid = 0
    for row in rows:
        if _valid(row):
            by_len.setdefault(_length(row), []).append(row["decode_tps"])
        else:
            invalid += 1
    med = {k: statistics.median(v) for k, v in by_len.items()}
    out = {"medians": med, "n": {k: len(v) for k, v in by_len.items()}, "invalid": invalid}
    if "1.5k" not in med or "2.5k" not in med:
        out["verdict"] = "no answer: a boundary cell has no valid row"
        return out
    if "4k" not in med:
        out["verdict"] = "no answer: no valid 4K row to compare the step with"
        return out
    step = med["1.5k"] / med["2.5k"] - 1
    after = med["2.5k"] / med["4k"] - 1
    out["step"], out["drop_2.5k_4k"] = step, after
    is_step = step >= STEP_MIN and step > after
    out["verdict"] = "step" if is_step else "smooth"
    if "1k" in med and "32k" in med and med["1k"] > med["32k"]:
        out["share_of_1k_32k_drop"] = (med["1.5k"] - med["2.5k"]) / (med["1k"] - med["32k"])
    return out


def grade(rows: list[dict]) -> dict:
    models: dict[str, list[dict]] = {}
    for row in rows:
        models.setdefault(row["model_id"], []).append(row)
    result = {}
    for model, mrows in sorted(models.items()):
        g = grade_model(mrows)
        g["without_round_0"] = grade_model([r for r in mrows if r.get("repeat") != 0])
        result[model] = g
    return result


def _pct(x):
    return "-" if x is None else f"{x * 100:+.1f}%"


def report(result: dict) -> str:
    lengths = ["1k", "1.5k", "2.5k", "4k", "8k", "32k"]
    lines = ["| model | " + " | ".join(lengths) + " | step 1.5K/2.5K | drop 2.5K/4K | verdict | without round 0 (diagnostic, not predeclared) |",
             "|---|" + "---|" * (len(lengths) + 4)]
    for model, g in result.items():
        med = g["medians"]
        cells = [f"{med[k]:.1f}" if k in med else "-" for k in lengths]
        lines.append(f"| {model} | " + " | ".join(cells)
                     + f" | {_pct(g.get('step'))} | {_pct(g.get('drop_2.5k_4k'))} | {g['verdict']}"
                     + f" | {g['without_round_0']['verdict']} ({_pct(g['without_round_0'].get('step'))}) |")
    for model, g in result.items():
        extra = f"share of 1K-to-32K drop {_pct(g['share_of_1k_32k_drop'])}" if "share_of_1k_32k_drop" in g else ""
        lines.append(f"\n{model}: rows per length {g['n']}, invalid {g['invalid']}. {extra}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(grade(load(sys.argv[1]))))
