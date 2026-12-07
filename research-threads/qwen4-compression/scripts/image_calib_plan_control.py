"""Control for image_calib_grade.py: does the allocator's plan depend on the per-layer sensitivity map at all?

    OMLX_SRC=<research oMLX checkout> python image_calib_plan_control.py --shipped <quantized oQ4e dir> --production-map <json> --out <json>

Runs `omlx.oq._build_quant_plan` on the shapes recovered from the shipped checkpoint's headers with three maps per level: the
recorded production map, the same scores inverted (0.05 - score) and a flat map; reports how many boost entries differ.
CPU only, no weights.
"""
import argparse, glob, json, os, struct, sys
sys.path.insert(0, os.environ["OMLX_SRC"])
import omlx.oq as oq
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--shipped", required=True); ap.add_argument("--production-map", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
md = Path(a.shipped); cfg = json.load(open(md / "config.json")); q = cfg["quantization"]; shapes = {}
for f in sorted(glob.glob(str(md / "*.safetensors"))):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; hdr = json.loads(fh.read(n))
    for k, v in hdr.items():
        if k == "__metadata__" or not k.endswith(".weight"): continue
        p = k[:-7]
        if p + ".scales" in hdr:
            b = (q.get(p) or {}).get("bits", q["bits"]); s = list(v["shape"]); s[-1] = s[-1] * 32 // b; shapes[p] = tuple(s)
        elif len(v["shape"]) >= 2: shapes[p] = tuple(v["shape"])
base = {k: v for k, v in cfg.items() if k != "quantization"}; base["_oq_non_quantizable"] = oq._build_non_quantizable_set(base)
vals = {int(k): v for k, v in json.load(open(a.production_map)).items()}
def plan(m, lvl):
    c = dict(base); c["_oq_sensitivity_map"] = {str(k): v for k, v in m.items()}; t = oq._bpw_targets_for_level(lvl)
    return oq._build_quant_plan(oq._budgeted_shapes(shapes, c), c, lvl, target_bpw=t[0], hard_cap_bpw=t[1])
def oqh_bits(m, lvl):
    c = dict(base); c["_oq_sensitivity_map"] = {str(k): v for k, v in m.items()}; t = oq._bpw_targets_for_level(lvl)
    pl = oq._build_quant_plan(oq._budgeted_shapes(shapes, c), c, lvl, target_bpw=t[0], hard_cap_bpw=t[1]); c["_oq_boost_map"] = pl.boost_map
    return oq._plan_oqh_bits(oq._budgeted_shapes(shapes, c), c, lvl, 64, lambda _p: None)
out = []
for lvl in (4, 3.5):
    ob, oi, of = oqh_bits(vals, lvl), oqh_bits({k: 0.05 - v for k, v in vals.items()}, lvl), oqh_bits({k: 0.01 for k in vals}, lvl)
    hist = lambda x: {b: sum(1 for v in x.values() if v == b) for b in sorted(set(x.values()))}
    out.append({"oqh_level": lvl, "targets": len(ob), "bits_histogram": hist(ob), "targets_differing_inverted": sum(ob[p] != oi[p] for p in ob), "targets_differing_flat": sum(ob[p] != of[p] for p in ob)})
    print(out[-1], flush=True)
for lvl in (3, 3.5, 4, 5):
    p, inv, flat = plan(vals, lvl), plan({k: 0.05 - v for k, v in vals.items()}, lvl), plan({k: 0.01 for k in vals}, lvl)
    diff = lambda x, y: sum(x.boost_map.get(k) != y.boost_map.get(k) for k in set(x.boost_map) | set(y.boost_map))
    out.append({"level": lvl, "boosts": len(p.boost_map), "entries_differing_inverted": diff(p, inv), "entries_differing_flat": diff(p, flat), "bpw": round(p.effective_bpw, 3)})
    print(out[-1], flush=True)
json.dump(out, open(a.out, "w"), indent=1)
