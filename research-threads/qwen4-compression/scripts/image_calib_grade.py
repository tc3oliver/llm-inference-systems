"""Grade image_calib_sens.py output against the rule fixed in image-calibration.md (CPU only, no weights).

    OMLX_SRC=<research oMLX checkout> python image_calib_grade.py --results <jsonl> --production-map <json: {layer: score}>
                                                                  --shipped <quantized oQ4e dir, headers only> --out <json>

Plan stage: the allocator (`omlx.oq._build_quant_plan`, level 4) is run on the tensor shapes recovered from the shipped
checkpoint's headers, once per score vector. Validity: the production map must reproduce the shipped bit assignment.
"""
import argparse, glob, itertools, json, os, struct, sys
sys.path.insert(0, os.environ["OMLX_SRC"])
import numpy as np
import omlx.oq as oq
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True); ap.add_argument("--production-map", required=True)
ap.add_argument("--level", type=float, default=4, help="oQ level of the plan stage; the predeclared rule is level 4")
ap.add_argument("--shipped-oqh", help="quantized oQ4h checkpoint dir; anchors the oQh plan against its omlx_oqh widths")
ap.add_argument("--shipped", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()

def rank(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="stable")] = np.arange(len(x)); return r
def spearman(x, y): return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1])

rows = [json.loads(l) for l in open(a.results)]
layers = sorted({r["layer"] for r in rows})
vec = {}
for r in rows: vec.setdefault((r["arm"], r["seed"]), {})[r["layer"]] = r
S = {k: [v[l]["score"] for l in layers] for k, v in vec.items()}
prod = json.load(open(a.production_map)); P = [prod[str(l)] for l in layers]

md = Path(a.shipped); cfg = json.load(open(md / "config.json")); q = cfg.get("quantization") or {}
shapes, qset = {}, set()
for f in sorted(glob.glob(str(md / "*.safetensors"))):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; hdr = json.loads(fh.read(n))
    for k, v in hdr.items():
        if k == "__metadata__" or not k.endswith(".weight"): continue
        p = k[:-7]
        if p + ".scales" in hdr:
            qset.add(p); bits = (q.get(p) or {}).get("bits", q.get("bits"))
            shp = list(v["shape"]); shp[-1] = shp[-1] * 32 // bits; shapes[p] = tuple(shp)
        elif len(v["shape"]) >= 2: shapes[p] = tuple(v["shape"])
base = {k: v for k, v in cfg.items() if k != "quantization"}
base["_oq_non_quantizable"] = oq._build_non_quantizable_set(base)
tg = oq._bpw_targets_for_level(a.level)

def plan_bits(scores):
    c = dict(base); c["_oq_sensitivity_map"] = {str(l): s for l, s in zip(layers, scores)}
    plan = oq._build_quant_plan(oq._budgeted_shapes(shapes, c), c, a.level, target_bpw=tg[0], hard_cap_bpw=tg[1])
    c["_oq_boost_map"] = plan.boost_map
    return {p: oq._get_predicate_bits(p + ".weight", c, a.level, 64)[0] for p in qset if p in oq._budgeted_shapes(shapes, c)}

def oqh_plan(scores):
    """Production oQ4h-hc8 widths of the 120 routed-expert targets: the affine plan's bytes reinvested by sensitivity."""
    c = dict(base); c["_oq_sensitivity_map"] = {str(l): s for l, s in zip(layers, scores)}
    pl = oq._build_quant_plan(oq._budgeted_shapes(shapes, c), c, a.level, target_bpw=tg[0], hard_cap_bpw=tg[1]); c["_oq_boost_map"] = pl.boost_map
    return oq._plan_oqh_bits(oq._budgeted_shapes(shapes, c), c, a.level, 64, lambda _p: None)

shipped_bits = {p: (q.get(p) or {}).get("bits", q.get("bits")) for p in qset}
pp = plan_bits(P) if len(layers) == 40 else None
plan_valid = None if pp is None else (sum(pp[p] != shipped_bits[p] for p in pp) == 0 if a.level == 4 else True)  # the shipped checkpoint is oQ4e: the anchor exists only at level 4
bits = {k: plan_bits(v) for k, v in S.items()} if len(layers) == 40 else {}
ndiff = lambda x, y: sum(x[p] != y[p] for p in x)

ob = {k: oqh_plan(v) for k, v in S.items()} if len(layers) == 40 else {}
T = [k for k in S if k[0] == "T"]; M = [k for k in S if k[0] == "M"]
out = {"plan_level": a.level, "layers": len(layers), "arms": sorted(S),
       "rho_T0_vs_production": spearman(S[T[0]], P) if len(layers) == 40 else None,
       "rho_TT": [spearman(S[x], S[y]) for x, y in itertools.combinations(T, 2)],
       "rho_MM": [spearman(S[x], S[y]) for x, y in itertools.combinations(M, 2)],
       "rho_TM": [spearman(S[x], S[y]) for x in T for y in M],
       "plan_matches_shipped_with_production_map": plan_valid,
       "plan_diff_TT": [ndiff(bits[x], bits[y]) for x, y in itertools.combinations(T, 2)] if bits else None,
       "plan_diff_TM": [ndiff(bits[x], bits[y]) for x in T for y in M] if bits else None}
if ob:
    hist = lambda x: {str(b): sum(1 for v in x.values() if v == b) for b in sorted(set(x.values()))}
    out["oqh"] = {"bits_histogram_T0": hist(ob[T[0]]), "bits_histogram_M0": hist(ob[M[0]]),
                  "plan_diff_TT": [ndiff(ob[x], ob[y]) for x, y in itertools.combinations(T, 2)],
                  "plan_diff_TM": [ndiff(ob[x], ob[y]) for x in T for y in M]}
if ob and a.shipped_oqh:
    sh = {p: v["bits"] for p, v in json.load(open(Path(a.shipped_oqh) / "config.json"))["omlx_oqh"]["tensors"].items()}
    out["oqh"]["plan_matches_shipped_oqh_with_production_map"] = {"targets": len(sh), "differing": sum(oqh_plan(P)[p] != sh[p] for p in sh)}
mi = {k: [vec[k][l]["score_image"] for l in layers] for k in M}; mt = {k: [vec[k][l]["score_text"] for l in layers] for k in M}
out["rho_image_vs_text_positions_in_M"] = {f"{k[1]}": spearman(mi[k], mt[k]) for k in M}
out["mean_image_over_text_mse_in_M"] = {f"{k[1]}": float(np.mean(np.array(mi[k]) / np.array(mt[k]))) for k in M}
mean = lambda x: float(np.mean(x)) if x else None
valid = (out["rho_T0_vs_production"] is not None and out["rho_T0_vs_production"] >= 0.9 and plan_valid
         and all(r >= 0.9 for r in out["rho_TT"] + out["rho_MM"]))
out["valid"] = bool(valid)
if not valid: out["verdict"] = "no answer: a validity condition failed"
elif mean(out["rho_TM"]) >= 0.9 and (mean(out["plan_diff_TM"]) <= mean(out["plan_diff_TT"])): out["verdict"] = "kill: image calibration does not change the decisions"
else: out["verdict"] = "proceed: ranking or plan differs beyond the text-seed noise"
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))
