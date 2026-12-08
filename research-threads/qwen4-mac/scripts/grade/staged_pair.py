"""Grade oqh-vs-oqe-staged-build.md: oQ4e against oQ4h-hc8 per cell, by the predeclared rule.

    python staged_pair.py DATA_DIR OUT.json       DATA_DIR holds raw-<arm>.jsonl and compare.jsonl

Decode ratio r = median(oQ4e) / median(oQ4h-hc8) over three rounds (six in the 2026-12-08 amendment, where five of six paired rounds replace "every"); r_i pairs the arms of one round (`repeat` is the
round). Verdict: oQ4e faster if r >= 1.03 and every r_i > 1; oQ4h-hc8 faster if r <= 1/1.03 and every r_i < 1; else no
difference. A cell where an arm's rounds spread more than 3% around their median is noisy and needs the worst round of
the faster arm to beat the best round of the other by 3%, else "not resolved"."""
import json, pathlib, statistics as st, sys

BAR, SHA = 1.03, "9722db09"
A, B = "Qwen4-35B-A3B-oQ4h-hc8-mtp", "Qwen4-35B-A3B-oQ4e-mtp"


def rows(d, arm):
    return [json.loads(x) for x in (d / f"raw-{arm}.jsonl").read_text().splitlines() if x.strip()]


def spread(v):
    return (max(v) - min(v)) / st.median(v)


def verdict(a, b):
    r, ri = st.median(b) / st.median(a), [y / x for x, y in zip(a, b)]
    need = len(ri) - (1 if len(ri) >= 6 else 0)  # six-round amendment: five of six
    if r >= BAR and sum(x > 1 for x in ri) >= need: v, fast, slow = "oQ4e faster", b, a
    elif r <= 1 / BAR and sum(x < 1 for x in ri) >= need: v, fast, slow = "oQ4h-hc8 faster", a, b
    else: return r, ri, "no difference at 3%", False
    noisy = spread(a) > 0.03 or spread(b) > 0.03
    if noisy and not min(fast) >= BAR * max(slow): v = "not resolved (noisy)"
    return r, ri, v, noisy


def main(d, out):
    d = pathlib.Path(d); ra, rb = rows(d, A), rows(d, B)
    bad = [r["run_id"] for r in ra + rb if not (r["server_git_sha"] or "").startswith(SHA)]
    res = {"rows_off_sha": bad, "cells": {}}
    for cell in sorted({r["cell"] for r in ra}):
        pa = sorted((r for r in ra if r["cell"] == cell), key=lambda r: r["repeat"])
        pb = sorted((r for r in rb if r["cell"] == cell), key=lambda r: r["repeat"])
        if len(pa) not in (3, 6) or len(pa) != len(pb):
            res["cells"][cell] = {"verdict": "incomplete", "rounds_a": len(pa), "rounds_b": len(pb)}; continue
        c = {}
        for name, f in (("decode_tps", lambda r: r["decode_tps"]),
                        ("ttft_s", lambda r: r["ttft_s"]),
                        ("prefill_tps", lambda r: r["prompt_tokens"] / r["prefill_s"] if r["prefill_s"] else None)):
            xa, xb = [f(r) for r in pa], [f(r) for r in pb]
            if None in xa + xb: c[name] = None; continue
            c[name] = {"a": xa, "b": xb, "median_a": st.median(xa), "median_b": st.median(xb),
                       "ratio": st.median(xb) / st.median(xa), "spread_a": spread(xa), "spread_b": spread(xb)}
        r, ri, v, noisy = verdict(c["decode_tps"]["a"], c["decode_tps"]["b"])
        c.update(decode_ratio=r, decode_pair_ratios=ri, verdict=v, noisy=noisy,
                 accept_a=[x["mtp"]["accept_rate"] for x in pa], accept_b=[x["mtp"]["accept_rate"] for x in pb])
        res["cells"][cell] = c
    json.dump(res, open(out, "w"), indent=1)
    for cell, c in res["cells"].items():
        if "decode_tps" in c and c["decode_tps"]:
            print(cell, c["verdict"], "r=%.3f" % c["decode_ratio"], "pairs", [round(x, 3) for x in c["decode_pair_ratios"]],
                  "dec", round(c["decode_tps"]["median_a"], 1), round(c["decode_tps"]["median_b"], 1),
                  "ttft", round(c["ttft_s"]["median_a"], 3), round(c["ttft_s"]["median_b"], 3), "acc", c["accept_a"], c["accept_b"])
        else:
            print(cell, c)


if __name__ == "__main__":
    main(*sys.argv[1:3])
