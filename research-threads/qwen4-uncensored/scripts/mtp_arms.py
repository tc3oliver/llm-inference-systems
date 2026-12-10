"""Analysis for the matched-head speed runs (RUNPLAN.md, "Matched-head controls on an official release").

    python mtp_arms.py RECORDS.jsonl OUT.json --arm KEY=MODEL_DIR_NAME ... --contrast NAME=NUM/DEN ...

Same rule as mtp_confirm.py, with arms and contrasts given on the command line. A prompt (kind, j) is valid when every arm and setting (off, d2)
produced exactly 256 output tokens. For each contrast: the geometric mean over valid prompts of the paired decode tok/s ratio NUM/DEN at depth 2
(primary) and with MTP off, and the paired differences of acceptance and tokens per cycle at depth 2, with percentile bootstrap intervals over prompts
(10,000 draws, seed 0). For each arm: depth-2 over MTP-off decode. Copy fields are read as in mtp_confirm.py: a missing `copy=` field with a matched MTP line
means zero copy tokens, which holds where the runtime prints the field only when copy cycles ran (true of v0.8.5, `_log_mtp_stats`).
"""
import argparse, collections, json
import numpy as np

p = argparse.ArgumentParser(); p.add_argument("records"); p.add_argument("out")
p.add_argument("--arm", action="append", required=True); p.add_argument("--contrast", action="append", required=True)
a = p.parse_args()
inv = dict(x.split("=", 1)[::-1] for x in a.arm)
rows = [json.loads(l) for l in open(a.records)]
D = collections.defaultdict(dict)
for r in rows:
    D[(inv[r["model"]], r["setting"])][(r["kind"], r["j"])] = r
assert len(D) == 2 * len(inv), "an arm or setting has no records"
prompts = set.intersection(*[set(v) for v in D.values()])
dropped = collections.Counter(); valid = []
for q in sorted(prompts):
    if all(D[k][q]["output_tokens"] == 256 for k in D): valid.append(q)
    else: dropped[q[0]] += 1
rng = np.random.default_rng(0)


def boot(x, geo):
    x = np.array(x); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(axis=1)
    f = np.exp if geo else (lambda v: v)
    return {"n": len(x), "estimate": float(f(x.mean())), "ci_low": float(f(np.percentile(b, 2.5))), "ci_high": float(f(np.percentile(b, 97.5)))}


def ratio(num, den):
    return boot([np.log(D[num][q]["decode_tps"] / D[den][q]["decode_tps"]) for q in valid], True)


def diff(m, x, y):
    def val(r):
        if m == "acc": return r["accepted"] / r["drafted"] if r.get("drafted") else None
        return r["mtp_tokens"] / r["cycles"] if r.get("cycles") else None
    v = [(val(D[x][q]), val(D[y][q])) for q in valid]
    return boot([s - t for s, t in v], False) if all(None not in t for t in v) else None


out = {"valid_prompts": len(valid), "dropped_by_kind": dict(dropped), "contrasts": {}, "mtp_gain_d2_over_off": {}}
for c in a.contrast:
    name, pair = c.split("=", 1); n, d = pair.split("/")
    out["contrasts"][name] = {"num": n, "den": d, "d2_ratio": ratio((n, "d2"), (d, "d2")), "off_ratio": ratio((n, "off"), (d, "off")),
                              "d2_minus": {m: diff(m, (n, "d2"), (d, "d2")) for m in ("acc", "tpc")}}
for k in inv.values():
    out["mtp_gain_d2_over_off"][k] = ratio((k, "d2"), (k, "off"))
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out, indent=1))
