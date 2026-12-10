"""Exact McNemar tests on per-sample scores of evals.run files, main against each comparator.

    python mcnemar.py DATA_DIR OUT.json

Pairs samples by (task, i); a sample counts as correct when score == 1.0. Reports b (main right, other wrong), c (main wrong,
other right) and the two-sided exact binomial p on b+c discordant pairs. Result files hold scores only.
"""
import json, math, pathlib, sys

N = "Qwen4-35B-A3B-Uncensored-"
ARMS = {"main": N + "oQ4h-hc8-mtp", "srcmtp": N + "oQ4h-hc8-mtp-srcmtp", "oq4e": N + "oQ4e-mtp", "oq4h": N + "oQ4h-mtp"}
ITEMS = [("code", "humaneval"), ("gsm8k", "gsm8k"), ("reasoning", "gsm8k"), ("tools", "tools"), ("tools", "tools_long"), ("vision", "vision")]


def load(d, item, task, arm):
    out = {}
    for line in (d / f"evals-{item}-{ARMS[arm]}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("task") == task and "i" in r and r.get("score") is not None:
            out[r["i"]] = r["score"] == 1.0
    return out


def exact_p(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main(d, out):
    d = pathlib.Path(d); res = {}
    for item, task in ITEMS:
        for other in ("oq4e", "oq4h", "srcmtp"):
            a, o = load(d, item, task, "main"), load(d, item, task, other)
            ids = sorted(set(a) & set(o))
            b = sum(a[i] and not o[i] for i in ids); c = sum(o[i] and not a[i] for i in ids)
            res[f"{item}/{task}/main-vs-{other}"] = {"n": len(ids), "main_correct": sum(a[i] for i in ids), "other_correct": sum(o[i] for i in ids),
                                                    "b_main_only": b, "c_other_only": c, "p_exact": exact_p(b, c)}
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res.items():
        print(f"{k:34s} n={v['n']:4d} main {v['main_correct']:4d} other {v['other_correct']:4d} b={v['b_main_only']:3d} c={v['c_other_only']:3d} p={v['p_exact']:.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
