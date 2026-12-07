"""Pareto front over oQh-family builds: size, KL and predicted decode speed, from measured one-component options.

    python -m tools.optkit.pareto_front SPEC.json --data DIR --out front.json

SPEC.json lists two bases (each a measured build with its KL file) and, per base, components with alternative options (each a
measured arm of that base, with its KL file and feature entry). A candidate takes at most one option per component of one base:
- size: base bytes plus the sum of option byte deltas (exact, the components are disjoint tensors), or the measured build if built;
- KL: the base's KL plus the sum of option KL deltas (Inferred: additivity), or the measured KL if built;
- decode: the cost model of tools/optkit/cost_model.py, fitted on every session without oQ4e (the oQe term is unvalidated), applied to the
  candidate's bytes read and unfused-layer count (Derived); a ratio over the reference build, never an absolute tok/s.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

from tools.optkit.bit_alloc import kl_all
from tools.optkit.cost_model import fit

OBJ = (("total_gb", -1), ("kl", -1), ("decode_1k", +1))  # (key, sign): +1 maximise, -1 minimise


def dominates(a: dict, b: dict) -> bool:
    ge = all(sign * (a[k] - b[k]) >= 0 for k, sign in OBJ)
    gt = any(sign * (a[k] - b[k]) > 0 for k, sign in OBJ)
    return ge and gt


def front(points: list[dict]) -> list[dict]:
    return [p for p in points if not any(dominates(q, p) for q in points if q is not p)]


def _t(par, ctx, f):
    return par["c"][ctx] + f["read_gb"] + par["p"] * f["unfused_gdn_layers"] + par["q"] * f["oqh_experts"]


RISK_ORDER = {"width-only": 0, "untested": 1, "structure": 2}


def tools_risk(chosen: list[dict]) -> str:
    """Worst of the options' `tools_risk` ("structure": a measured tools loss beyond what KL implies; "untested": no tools score yet)."""
    return max((o.get("tools_risk", "width-only") for o in chosen), key=RISK_ORDER.__getitem__, default="width-only")


def candidates(spec: dict, feats: dict, kl: dict, par: dict, ref: str) -> list[dict]:
    out = []
    for base in spec["bases"]:
        b = feats[base["feature"]]
        comps = base["components"]
        for pick in itertools.product(*[[None] + list(c["options"]) for c in comps]):
            chosen = [o for o in pick if o is not None]
            key = tuple(sorted(o["name"] for o in chosen))
            built = next((x for x in base.get("built", []) + [{"options": [], "feature": base["feature"]}] if tuple(sorted(x["options"])) == key), None)
            if built:
                f, k = feats[built["feature"]], kl[built["feature"]]
                total, read, unf = f["total_gb"], f["read_gb"], f["unfused_gdn_layers"]
                basis = {"size": "measured", "kl": "measured"}
            else:
                total = b["total_gb"] + sum(feats[o["feature"]]["total_gb"] - b["total_gb"] for o in chosen)
                read = b["read_gb"] + sum(feats[o["feature"]]["read_gb"] - b["read_gb"] for o in chosen)
                unf = b["unfused_gdn_layers"]
                for o in chosen:
                    if o.get("sets_unfused") is not None:
                        unf = o["sets_unfused"]
                k = kl[base["feature"]] + sum(kl[o["feature"]] - kl[base["feature"]] for o in chosen)
                basis = {"size": "additive bytes", "kl": "additive (Inferred)"}
            f = {"read_gb": read, "unfused_gdn_layers": unf, "oqh_experts": 1}
            rf = feats[ref]
            dec = {c: _t(par, c, rf) / _t(par, c, f) for c in ("1k", "8k")}
            out.append({"base": base["name"], "options": list(key), "built": bool(built), "total_gb": total, "kl": k,
                        "decode_1k": dec["1k"], "decode_8k": dec["8k"], "basis": basis,
                        "tools_risk": tools_risk(chosen)})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("spec")
    p.add_argument("--data", required=True, help="the data directory the spec's file names are relative to")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    spec = json.load(open(a.spec))
    data = Path(a.data)
    feats = {x["name"]: x for f in spec["features"] for x in json.load(open(data / f))}
    kl = {n: kl_all(data / f) for n, f in spec["kl"].items()}
    rows = [json.loads(x) for x in open(data / spec["ratios"]) if x.strip()]
    rows = [r for r in rows if "oQ4e" not in (r["arm"], r["ref"])]
    par = fit(rows, feats)
    cands = candidates(spec, feats, kl, par, spec["reference"])
    fr = front(cands)
    for c in cands:
        c["on_front"] = any(c is f for f in fr)
    json.dump({"reference": spec["reference"], "fit_rows": len(rows), "params": {"p": float(par["p"]), "q": float(par["q"]),
               "c": {k: float(v) for k, v in par["c"].items()}}, "candidates": cands}, open(a.out, "w"), indent=1)
    print(len(cands), "candidates,", len(fr), "on the front,", sum(1 for c in fr if not c["built"]), "unbuilt on the front")
    return 0


if __name__ == "__main__":
    sys.exit(main())
