"""Does mean KL predict the tools-task score? Fit tools = a + b*KL on builds that changed only a width, and read the residuals of builds that changed structure.

    python -m tools.optkit.task_quality SPEC.json --data DIR --out table.json

SPEC rows: build, group ("quant" = bit widths and PLE only, "structure" = pruned experts or re-quantized GDN projections), a tools eval file with the
model id to read, a quant_kl score file. Scores are per-sample 0/1 of the same task (seed 0, n = 200), so each is a proportion with a Wilson interval.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from tools.optkit.bit_alloc import kl_all


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / 2 / n) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return c - h, c + h


def ols(xs: list[float], ys: list[float]) -> tuple[float, float]:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def tools_scores(path: Path, model: str, task: str = "tools") -> list[float]:
    rows = [json.loads(x) for x in open(path) if x.strip()]
    return [r["score"] for r in rows if r.get("kind") == "sample" and r.get("task") == task and r.get("model") == model]


def table(spec: list[dict], data: Path) -> dict:
    rows = []
    for r in spec:
        s = tools_scores(data / r["tools_file"], r["model"])
        k = sum(s)
        lo, hi = wilson(k, len(s))
        rows.append({**{x: r[x] for x in ("build", "group", "note")}, "n": len(s), "tools": k / len(s), "ci_low": lo, "ci_high": hi,
                     "kl": kl_all(data / r["kl_file"])})
    quant = [r for r in rows if r["group"] == "quant"]
    a, b = ols([r["kl"] for r in quant], [r["tools"] for r in quant])
    for r in rows:
        r["tools_from_kl_line"] = a + b * r["kl"]
        r["residual"] = r["tools"] - r["tools_from_kl_line"]
        r["ci_excludes_line"] = not (r["ci_low"] <= r["tools_from_kl_line"] <= r["ci_high"])
    return {"fit": {"intercept": a, "slope": b, "builds": [r["build"] for r in quant]}, "rows": rows}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("spec")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = table(json.load(open(a.spec)), Path(a.data))
    json.dump(out, open(a.out, "w"), indent=1)
    print(out["fit"])
    for r in out["rows"]:
        print(f"{r['build']:22}{r['group']:10} n{r['n']} tools {r['tools']:.3f} ({r['ci_low']:.3f},{r['ci_high']:.3f}) KL {r['kl']:.4f} "
              f"line {r['tools_from_kl_line']:.3f} resid {r['residual']:+.3f} {'OUTSIDE' if r['ci_excludes_line'] else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
