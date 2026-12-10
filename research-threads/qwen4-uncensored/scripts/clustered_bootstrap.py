"""Paired bootstrap clustered by problem for sampled HumanEval (RUNPLAN.md rule).

    python clustered_bootstrap.py DATA_DIR OUT.json

Reads evals-codesample-s<seed>-<model>.jsonl (rows with task_id and score). Per problem and arm the pass rate is the mean over the seeds; the statistic
is the mean over problems of (main - other); 95% percentile interval over 10,000 resamples of problems, seed 0.
"""
import json, pathlib, sys
import numpy as np

N = "Qwen4-35B-A3B-Uncensored-"
ARMS = {"main": N + "oQ4h-hc8-mtp", "oq4e": N + "oQ4e-mtp", "oq4h": N + "oQ4h-mtp"}


def rates(d, model):
    by = {}
    for f in sorted(d.glob(f"evals-codesample-s*-{model}.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if r.get("task") == "humaneval" and r.get("task_id") is not None and r.get("score") is not None:
                by.setdefault(r["task_id"], []).append(r["score"])
    return by


d = pathlib.Path(sys.argv[1]); R = {a: rates(d, m) for a, m in ARMS.items()}
ids = sorted(set.intersection(*[set(v) for v in R.values()])); rng = np.random.default_rng(0)
idx = rng.integers(0, len(ids), (10000, len(ids))); out = {"n_problems": len(ids),
    "samples_per_arm": {a: sum(len(R[a][i]) for i in ids) for a in R}, "pass_rate": {a: float(np.mean([np.mean(R[a][i]) for i in ids])) for a in R}}
for o in ("oq4e", "oq4h"):
    x = np.array([np.mean(R["main"][i]) - np.mean(R[o][i]) for i in ids])
    b = x[idx].mean(axis=1)
    out[f"main-vs-{o}"] = {"diff": float(x.mean()), "ci_low": float(np.percentile(b, 2.5)), "ci_high": float(np.percentile(b, 97.5))}
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
