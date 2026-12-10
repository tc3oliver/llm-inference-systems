"""Paired bootstrap over prompts for mtp-multiprompt.jsonl (RUNPLAN.md rule).

    python mtp_analysis.py mtp-multiprompt.jsonl OUT.json

Per (arm, setting, prompt): decode tok/s, acceptance = accepted/drafted, tokens per cycle = mtp_tokens/cycles, copy share = tokens accepted from the context-copy draft path over tokens (needs enrich_mtp.py output). Differences main minus other, paired by
prompt, mean with a percentile 95% interval over prompts (10,000 draws, seed 0). The MTP gain is decode(depth)/decode(off) of the same arm and prompt.
"""
import json, sys, collections
import numpy as np

N = "Qwen4-35B-A3B-Uncensored-"
ARMS = {"main": N + "oQ4h-hc8-mtp", "srcmtp": N + "oQ4h-hc8-mtp-srcmtp", "oq4e": N + "oQ4e-mtp", "oq4h": N + "oQ4h-mtp"}
rows = [json.loads(l) for l in open(sys.argv[1])]
D = collections.defaultdict(dict)  # (arm, setting) -> {prompt: metrics}
inv = {v: k for k, v in ARMS.items()}
for r in rows:
    if r["decode_tps"] is None: continue
    D[(inv[r["model"]], r["setting"])][(r["kind"], r["j"])] = {
        "tps": r["decode_tps"], "acc": r["accepted"] / r["drafted"] if r.get("drafted") else None,
        "tpc": r["mtp_tokens"] / r["cycles"] if r.get("cycles") else None,
        "copy": r["copy_accepted"] / r["mtp_tokens"] if r.get("copy_accepted") is not None and r.get("mtp_tokens") else None}
rng = np.random.default_rng(0)


def paired(x, y, fn):
    ids = sorted(set(x) & set(y)); v = [fn(x[i], y[i]) for i in ids]
    if not v or any(a is None for a in v): return None
    v = np.array(v); b = v[rng.integers(0, len(v), (10000, len(v)))].mean(axis=1)
    return {"n": len(v), "mean_diff": float(v.mean()), "ci_low": float(np.percentile(b, 2.5)), "ci_high": float(np.percentile(b, 97.5))}


out = {"n_records": len(rows), "per_arm_means": {}, "main_minus": {}, "mtp_gain_main_minus": {}}
for (arm, s), d in sorted(D.items()):
    out["per_arm_means"][f"{arm}/{s}"] = {m: (float(np.mean([v[m] for v in d.values() if v[m] is not None])) if any(v[m] is not None for v in d.values()) else None) for m in ("tps", "acc", "tpc", "copy")} | {"n": len(d)}
for other in ("srcmtp", "oq4e", "oq4h"):
    for s in ("off", "d1", "d2"):
        for m in ("tps", "acc", "tpc", "copy"):
            if s == "off" and m != "tps": continue
            out["main_minus"][f"{other}/{s}/{m}"] = paired(D[("main", s)], D[(other, s)], lambda a, b, m=m: None if a[m] is None or b[m] is None else a[m] - b[m])
    for s in ("d1", "d2"):
        def gain(arm):
            return {k: v["tps"] / D[(arm, "off")][k]["tps"] for k, v in D[(arm, s)].items() if k in D[(arm, "off")]}
        gm, go = gain("main"), gain(other)
        out["mtp_gain_main_minus"][f"{other}/{s}"] = paired({k: {"g": v} for k, v in gm.items()}, {k: {"g": v} for k, v in go.items()}, lambda a, b: a["g"] - b["g"])
json.dump(out, open(sys.argv[2], "w"), indent=1)
for k, v in out["main_minus"].items(): print(k, v and {a: round(b, 4) for a, b in v.items()})
for k, v in out["mtp_gain_main_minus"].items(): print("gain", k, v and {a: round(b, 4) for a, b in v.items()})
