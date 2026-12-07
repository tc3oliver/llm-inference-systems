"""Collect task #13 grading outputs into data/raw/fp8-trunk/ (scores and counts only, never text).

usage: python aggregate.py --speed SPEED_DIR --evals EVALS_DIR --out DATA_DIR
Writes speed.csv (one row per timed bench), tools.csv (one row per case and arm),
gsm8k.csv (one row per question and arm, when lm_eval sample logs exist) and grade-summary.json.
"""

import argparse
import csv
import glob
import json
import math
import re
import statistics as st
from pathlib import Path

BENCH = re.compile(r"^(?P<setting>[a-z0-9-]+)-(?P<arm>[AO])-c(?P<c>\d+)-r(?P<pos>\d+)\.json$")


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def speed(d, out):
    rows = []
    for f in sorted(Path(d).glob("*.json")):
        m = BENCH.match(f.name)
        if not m:
            continue
        r = json.loads(f.read_text())
        pos = int(m["pos"])
        rows.append({"setting": m["setting"], "arm": m["arm"], "concurrency": int(m["c"]), "order_pos": pos,
                     "seed": pos // 2, "completed": r.get("completed"),
                     "total_output_tokens": r.get("total_output_tokens"),
                     "median_tpot_ms": r.get("median_tpot_ms"), "mean_tpot_ms": r.get("mean_tpot_ms"),
                     "p99_tpot_ms": r.get("p99_tpot_ms"), "median_ttft_ms": r.get("median_ttft_ms"),
                     "median_itl_ms": r.get("median_itl_ms"), "output_throughput": r.get("output_throughput"),
                     "date": r.get("date")})
    rows.sort(key=lambda x: (x["setting"], x["concurrency"], x["order_pos"]))
    with open(out / "speed.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for key in sorted({(r["setting"], r["concurrency"]) for r in rows}):
        a = [r["median_tpot_ms"] for r in rows if (r["setting"], r["concurrency"]) == key and r["arm"] == "A"]
        o = [r["median_tpot_ms"] for r in rows if (r["setting"], r["concurrency"]) == key and r["arm"] == "O"]
        summ[f"{key[0]}/c{key[1]}"] = {"A_mean_median_tpot_ms": st.mean(a), "O_mean_median_tpot_ms": st.mean(o),
                                       "A_over_O": st.mean(a) / st.mean(o), "reps": [len(a), len(o)]}
    return len(rows), summ


def tools(d, out):
    per = {}
    rows = []
    for arm in "AO":
        lines = (Path(d) / f"tools-{arm}.jsonl").read_text().splitlines()
        s = [json.loads(line) for line in lines if '"kind": "sample"' in line]
        per[arm] = [x["score"] for x in s]
        for x in s:
            rows.append({"arm": arm, "case": x["i"], "score": x["score"], "name_correct": x["name_correct"],
                         "malformed_tool_call": x.get("malformed_tool_call", 0.0),
                         "completion_tokens": x.get("completion_tokens")})
    with open(out / "tools.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    a, o = per["A"], per["O"]
    b = sum(x > y for x, y in zip(a, o))
    c = sum(x < y for x, y in zip(a, o))
    mal = {arm: st.mean(r["malformed_tool_call"] for r in rows if r["arm"] == arm) for arm in "AO"}
    return len(rows), {"n": len(a), "A_score": st.mean(a), "O_score": st.mean(o), "A_only": b, "O_only": c,
                       "mcnemar_p": mcnemar(b, c), "A_malformed": mal["A"], "O_malformed": mal["O"]}


def gsm8k(d, out):
    per, rows = {}, []
    for arm in "AO":
        files = glob.glob(str(Path(d) / f"gsm8k-{arm}" / "**" / "samples_gsm8k_*.jsonl"), recursive=True)
        if not files:
            return 0, None
        s = [json.loads(line) for line in Path(max(files)).read_text().splitlines()]
        per[arm] = {}
        strict = {x["doc_id"]: x["exact_match"] for x in s if x["filter"] == "strict-match"}
        for x in s:
            if x["filter"] != "flexible-extract":
                continue
            per[arm][x["doc_id"]] = float(x["exact_match"])
            rows.append({"arm": arm, "doc_id": x["doc_id"], "exact_match_flexible": float(x["exact_match"]),
                         "exact_match_strict": strict.get(x["doc_id"]),
                         "doc_hash": x.get("doc_hash"), "prompt_hash": x.get("prompt_hash")})
    with open(out / "gsm8k.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ids = sorted(set(per["A"]) & set(per["O"]))
    a = [per["A"][i] for i in ids]
    o = [per["O"][i] for i in ids]
    b = sum(x > y for x, y in zip(a, o))
    c = sum(x < y for x, y in zip(a, o))
    pa, po = st.mean(a), st.mean(o)
    return len(rows), {"n": len(ids), "A_acc": pa, "O_acc": po, "A_only": b, "O_only": c,
                       "mcnemar_p": mcnemar(b, c), "se_O_pp": 100 * math.sqrt(po * (1 - po) / len(ids))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--speed", required=True)
    p.add_argument("--evals", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    n_s, s = speed(a.speed, out)
    n_t, t = tools(a.evals, out)
    n_g, g = gsm8k(a.evals, out)
    summary = {"speed": s, "tools": t, "gsm8k": g, "rows": {"speed.csv": n_s, "tools.csv": n_t, "gsm8k.csv": n_g}}
    (out / "grade-summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
