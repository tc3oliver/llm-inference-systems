"""Analysis for the MTP confirmation run (RUNPLAN.md rule).

    python mtp_confirm.py mtp-confirm.jsonl OUT.json

A prompt (kind, j) is valid when every arm and setting produced exactly 256 output tokens. Primary: geometric mean over valid prompts of the paired
decode tok/s ratio main/other at depth 2, percentile bootstrap over prompts (10,000 draws, seed 0). Secondary: the same ratio with MTP off, differences
of acceptance, tokens per cycle and copy share, and each arm's depth-2 over MTP-off decode ratio.
Copy fields: the records keep them as parsed (null when the finish line had no `copy=` field). This runtime prints the field only when
`stats.copy_cycles` is nonzero (omlx/patches/mlx_lm_mtp/batch_generator.py, `_log_mtp_stats`), so for records with a matched MTP line (cycles not null)
the analysis reads a missing copy field as zero copy tokens; records without a matched MTP line stay null. Valid only for this runtime build.
"""
import collections, json, sys
import numpy as np

N = "Qwen4-35B-A3B-Uncensored-"
ARMS = {"main": N + "oQ4h-hc8-mtp", "srcmtp": N + "oQ4h-hc8-mtp-srcmtp", "oq4e": N + "oQ4e-mtp", "oq4h": N + "oQ4h-mtp"}
inv = {v: k for k, v in ARMS.items()}
rows = [json.loads(l) for l in open(sys.argv[1])]
D = collections.defaultdict(dict)
for r in rows:
    D[(inv[r["model"]], r["setting"])][(r["kind"], r["j"])] = r
prompts = set.intersection(*[set(v) for v in D.values()]) if D else set()
dropped = collections.Counter(); valid = []
for p in sorted(prompts):
    if all(D[k][p]["output_tokens"] == 256 for k in D): valid.append(p)
    else: dropped[p[0]] += 1
rng = np.random.default_rng(0)


def boot(x, geo):
    x = np.array(x); b = x[rng.integers(0, len(x), (10000, len(x)))].mean(axis=1)
    f = np.exp if geo else (lambda v: v)
    m = x.mean()
    return {"n": len(x), "estimate": float(f(m)), "ci_low": float(f(np.percentile(b, 2.5))), "ci_high": float(f(np.percentile(b, 97.5)))}


def ratio(num, den):
    return boot([np.log(D[num][p]["decode_tps"] / D[den][p]["decode_tps"]) for p in valid], True)


def diff(m, a, b):
    def val(r):
        if m == "acc": return r["accepted"] / r["drafted"] if r.get("drafted") else None
        if m == "tpc": return r["mtp_tokens"] / r["cycles"] if r.get("cycles") else None
        return (r.get("copy_accepted") or 0) / r["mtp_tokens"] if r.get("mtp_tokens") else None  # no copy= field means no copy cycles
    v = [(val(D[a][p]), val(D[b][p])) for p in valid]
    return boot([x - y for x, y in v], False) if all(None not in t for t in v) else None


out = {"valid_prompts": len(valid), "dropped_by_kind": dict(dropped), "primary_d2_ratio_main_over": {}, "off_ratio_main_over": {}, "d2_minus": {}, "mtp_gain_d2_over_off": {}}
for o in ("oq4h", "oq4e", "srcmtp"):
    out["primary_d2_ratio_main_over"][o] = ratio(("main", "d2"), (o, "d2"))
    out["off_ratio_main_over"][o] = ratio(("main", "off"), (o, "off"))
    out["d2_minus"][o] = {m: diff(m, ("main", "d2"), (o, "d2")) for m in ("acc", "tpc", "copy")}
for a in ARMS:
    out["mtp_gain_d2_over_off"][a] = ratio((a, "d2"), (a, "off"))
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out, indent=1))
