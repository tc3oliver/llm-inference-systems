"""Grade oqh-vs-oqe-quality.md: oQ4e against oQ4h-hc8 by the predeclared gates.

    python quality_pair.py DATA_DIR OUT.json     DATA_DIR holds evals-<task>-<model>.jsonl and kl-<model>.jsonl

tools, gsm8k, vision: oQ4e score >= the lower bound of oQ4h-hc8's Wilson 95% interval (the summary row's ci_low).
tools_long: oQ4e score >= hc8's - 0.05 and its share of turns with no parsable call <= hc8's + 0.03; uninformative if hc8 < 0.70."""
import json, pathlib, sys

A, B = "Qwen4-35B-A3B-oQ4h-hc8-mtp", "Qwen4-35B-A3B-oQ4e-mtp"


def load(d, task, m):
    rows = [json.loads(x) for x in (d / f"evals-{task}-{m}.jsonl").read_text().splitlines() if x.strip()]
    s = [r for r in rows if r.get("kind") == "summary"][0]
    return s, [r for r in rows if r.get("kind") == "sample"]


def unparsed(samples):
    v = [r.get("parsed") for r in samples]
    return None if not v or None in v else 1 - sum(v) / len(v)


def main(d, out):
    d = pathlib.Path(d); res = {}
    for t in ("tools", "gsm8k", "vision"):
        (a, _), (b, _) = load(d, t, A), load(d, t, B)
        res[t] = {"n": [a["n"], b["n"]], "hc8": a["score"], "oq4e": b["score"], "hc8_ci": [a["ci_low"], a["ci_high"]],
                  "oq4e_ci": [b["ci_low"], b["ci_high"]], "errors": [a["error"], b["error"]],
                  "pass": b["score"] >= a["ci_low"] and not a["error"] and not b["error"]}
    (a, sa), (b, sb) = load(d, "tools_long", A), load(d, "tools_long", B)
    ua, ub = unparsed(sa), unparsed(sb)
    ok = None not in (ua, ub)
    res["tools_long"] = {"n": [a["n"], b["n"]], "hc8": a["score"], "oq4e": b["score"], "hc8_unparsed": ua, "oq4e_unparsed": ub,
                         "errors": [a["error"], b["error"]], "informative": a["score"] >= 0.70,
                         "pass": (b["score"] >= a["score"] - 0.05 and ub <= ua + 0.03 and a["score"] >= 0.70) if ok else None}
    kl = {}
    for m in (A, B):
        p = d / f"kl-{m}.jsonl"
        kl[m] = {r["category"]: {k: r.get(k) for k in ("kl_mean", "kl_p99", "top1_agreement", "n_tokens")}
                 for r in map(json.loads, p.read_text().splitlines()) if "category" in r} if p.exists() else None
    res["kl"] = kl
    res["verdict"] = "oQ4e not worse" if all(res[t]["pass"] for t in ("tools", "gsm8k", "vision", "tools_long")) else \
        "not shown: failed or unresolved gates " + ", ".join(t for t in ("tools", "gsm8k", "vision", "tools_long") if not res[t]["pass"])
    json.dump(res, open(out, "w"), indent=1)
    for t in ("tools", "gsm8k", "vision", "tools_long"):
        print(t, {k: v for k, v in res[t].items() if k != "errors"})
    print(res["verdict"])
    for m, v in kl.items():
        print(m, v and v.get("all"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
