"""Decode-speed cost model for Qwen4 builds, fitted on in-session speed ratios and backtested leave-one-session-out.

    python -m tools.optkit.cost_model features NAME=DIR ... --out features.json
    python -m tools.optkit.cost_model ratios SESSIONS.json --data DIR --out ratios.jsonl
    python -m tools.optkit.cost_model backtest features.json ratios.jsonl --out backtest.json

T(build, ctx) = c_ctx + R(build) + p * U(build) + q * F(build), in GB of bytes read per token (see allocator-v2.md):
R = bytes read per decoded token, U = GDN layers whose four input projections differ in format (unfused), F = 1 for
Hadamard-rotated routed experts. Targets are ratios of tok/s between two builds of one session, so each ratio r gives
the equation r * T(arm) = T(ref) (r = tps arm / tps ref), linear in (c_ctx, p, q).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

READ_FULL = ("gdn", "attention", "router", "shared_expert", "hc", "lm_head")
IN_PROJ = re.compile(r"layers\.(\d+)\.linear_attn\.in_proj_(qkv|z|a|b)$")
GB = 1e9


def features(name: str, path: str) -> dict:
    from tools.optkit.adapter import breakdown

    cfg = json.load(open(Path(path) / "config.json"))
    tc = cfg.get("text_config", cfg)
    n_exp, top_k = int(tc["num_experts"]), int(tc["num_experts_per_tok"])
    comp = breakdown(path)["components"]
    read = sum(comp.get(c, {}).get("bytes", 0) for c in READ_FULL)
    read += comp.get("routed_experts", {}).get("bytes", 0) * top_k / n_exp
    q = cfg["quantization"]
    default = (q["bits"], q["group_size"], q.get("mode", "affine"))
    specs: dict[int, dict] = {}
    for key, v in q.items():
        m = IN_PROJ.search(key)
        if m and isinstance(v, dict):
            specs.setdefault(int(m.group(1)), {})[m.group(2)] = (v["bits"], v["group_size"], v.get("mode", "affine"))
    layers = {int(m.group(1)) for k in q if (m := IN_PROJ.search(k))}
    # A layer with no per-tensor entry for a projection uses the default format; GDN layers are those that hold in_proj tensors.
    gdn_layers = sorted({li for li, c in breakdown(path)["layers"].items() if c.get("gdn")})
    unfused = sum(1 for li in gdn_layers
                  if len({specs.get(li, {}).get(p, default) for p in ("qkv", "z", "a", "b")}) > 1)
    return {"name": name, "read_gb": read / GB, "total_gb": sum(v["bytes"] for v in comp.values()) / GB,
            "routed_gb": comp.get("routed_experts", {}).get("bytes", 0) / GB, "experts": n_exp, "top_k": top_k,
            "unfused_gdn_layers": unfused, "gdn_layers": len(gdn_layers), "oqh_experts": int("omlx_oqh" in cfg),
            "per_layer_in_proj_entries": len(layers)}


def median_tps(rows: list[dict], cell: str, key: str = "decode_tps") -> float | None:
    v = [r[key] for r in rows if r.get("cell") == cell and r.get(key)]
    return statistics.median(v) if v else None


def ratios(spec: dict, data: Path) -> list[dict]:
    """spec: {session: {ref: {file, name}, arms: [{file, name}], cells: {ctx: cell}}}. One row per (session, arm, ctx)."""
    out = []
    for sess, s in spec.items():
        def med(entry, cell):
            rows = [json.loads(x) for x in open(data / entry["file"]) if x.strip()]
            rows = [r for r in rows if r.get("model_id") == entry.get("model_id", r.get("model_id"))] or rows
            return (median_tps(rows, cell), sum(1 for r in rows if r.get("cell") == cell and r.get("decode_tps")),
                    median_tps(rows, cell, "peak_rss_gb"))
        for ctx, cell in s["cells"].items():
            ref, nref, ref_rss = med(s["ref"], cell)
            for arm in s["arms"]:
                v, n, arm_rss = med(arm, cell)
                out.append({"session": sess, "ctx": ctx, "ref": s["ref"]["name"], "arm": arm["name"], "ref_tps": ref,
                            "arm_tps": v, "ref_rss_gb": ref_rss, "arm_rss_gb": arm_rss, "ratio": v / ref if v and ref else None, "n_ref": nref, "n_arm": n,
                            "source_ref": s["ref"]["file"], "source_arm": arm["file"], "cell": cell})
    return [r for r in out if r["ratio"] is not None]


def _row_eq(r, feats, ctxs):
    """Coefficients (over [c_ctx..., p, q]) and right-hand side of  r*T(arm) - T(ref) = 0, with r = tps(arm)/tps(ref)."""
    a, b = feats[r["arm"]], feats[r["ref"]]
    x = np.zeros(len(ctxs) + 2)
    x[ctxs.index(r["ctx"])] = r["ratio"] - 1.0
    x[-2] = r["ratio"] * a["unfused_gdn_layers"] - b["unfused_gdn_layers"]
    x[-1] = r["ratio"] * a["oqh_experts"] - b["oqh_experts"]
    return x, b["read_gb"] - r["ratio"] * a["read_gb"]


def fit(rows, feats, kernel_terms=True):
    ctxs = sorted({r["ctx"] for r in rows})
    X, y = zip(*(_row_eq(r, feats, ctxs) for r in rows))
    X, y = np.array(X), np.array(y)
    if not kernel_terms:
        X = X[:, :-2]
    sol = np.linalg.lstsq(X, y, rcond=None)[0]
    par = {"c": dict(zip(ctxs, sol[:len(ctxs)]))}
    par["p"], par["q"] = (sol[-2], sol[-1]) if kernel_terms else (0.0, 0.0)
    return par


def predict(r, feats, par):
    def T(f):
        return par["c"][r["ctx"]] + f["read_gb"] + par["p"] * f["unfused_gdn_layers"] + par["q"] * f["oqh_experts"]
    return float(T(feats[r["ref"]]) / T(feats[r["arm"]]))


def backtest(rows, feats, kernel_terms=True):
    out = []
    for s in sorted({r["session"] for r in rows}):
        train = [r for r in rows if r["session"] != s]
        par = fit(train, feats, kernel_terms)
        for r in (x for x in rows if x["session"] == s):
            if r["ctx"] not in par["c"]:
                out.append({**r, "pred_ratio": None, "note": "context not in the training sessions"})
                continue
            pr = predict(r, feats, par)
            out.append({**r, "pred_ratio": pr, "rel_err": pr / r["ratio"] - 1.0, "params": {"p": float(par["p"]), "q": float(par["q"])}})
    return out


def rank_inversions(rows, thresh=0.03):
    """Per (session, ctx): arm pairs measured >thresh apart (arm_tps incl. ref=1) that the model orders the other way."""
    bad, n = [], 0
    for s in sorted({r["session"] for r in rows}):
        for ctx in sorted({r["ctx"] for r in rows if r["session"] == s}):
            grp = [r for r in rows if r["session"] == s and r["ctx"] == ctx and r.get("pred_ratio")]
            items = [(r["arm"], r["ratio"], r["pred_ratio"]) for r in grp]
            if grp:
                items.append((grp[0]["ref"], 1.0, 1.0))
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    (a, ma, pa), (b, mb, pb) = items[i], items[j]
                    if abs(ma / mb - 1) > thresh:
                        n += 1
                        if (ma > mb) != (pa > pb):
                            bad.append({"session": s, "ctx": ctx, "pair": [a, b], "measured": [ma, mb], "predicted": [pa, pb]})
    return bad, n


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features"); f.add_argument("builds", nargs="+", help="NAME=DIR"); f.add_argument("--out", required=True)
    r = sub.add_parser("ratios"); r.add_argument("spec"); r.add_argument("--data", required=True); r.add_argument("--out", required=True)
    b = sub.add_parser("backtest"); b.add_argument("features"); b.add_argument("ratios"); b.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "features":
        json.dump([features(n, d) for n, d in (x.split("=", 1) for x in a.builds)], open(a.out, "w"), indent=1)
    elif a.cmd == "ratios":
        with open(a.out, "w") as fh:
            for row in ratios(json.load(open(a.spec)), Path(a.data)):
                fh.write(json.dumps(row) + "\n")
    else:
        feats = {x["name"]: x for x in json.load(open(a.features))}
        rows = [json.loads(x) for x in open(a.ratios) if x.strip()]
        res = {}
        for label, kt in (("full", True), ("bytes_only", False)):
            bt = backtest(rows, feats, kt)
            scored = [x for x in bt if x.get("pred_ratio")]
            errs = [abs(x["rel_err"]) for x in scored]
            bad, npairs = rank_inversions(bt)
            res[label] = {"n_predictions": len(scored), "within_7pct": int(sum(e <= 0.07 for e in errs)), "max_abs_err": max(errs) if errs else None,
                          "median_abs_err": statistics.median(errs) if errs else None, "rank_pairs": npairs, "rank_inversions": bad, "rows": bt}
        json.dump(res, open(a.out, "w"), indent=1)
        for k, v in res.items():
            print(k, {x: v[x] for x in ("n_predictions", "within_7pct", "max_abs_err", "median_abs_err", "rank_pairs")}, "inversions", len(v["rank_inversions"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
