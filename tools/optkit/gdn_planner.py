"""Plan-only run of oMLX's oQ quantizer on Qwen4: the per-tensor format of the four GDN input projections.

Runs `quantize_oq_streaming` up to its bit plan with a saved sensitivity map and the cached imatrix (nothing is calibrated,
no weight is quantized, nothing is written), captures the plan, and reports the format and quantized bytes of
`linear_attn.in_proj_{qkv,z,a,b}` in every layer. The oMLX checkout comes from PYTHONPATH, so the same script plans
against any revision. `--rule qkv` replaces the "widest in group" unification with "the format of the largest member".
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

IN_PROJ = re.compile(r"\.layers\.(\d+)\.linear_attn\.in_proj_(qkv|z|a|b)$")


class _Captured(Exception):
    pass


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="BF16 checkpoint directory")
    p.add_argument("--imatrix", required=True, help="imatrix cache path (the one the published builds used)")
    p.add_argument("--sensitivity", required=True, help="JSON {layer: score} as the build measured it")
    p.add_argument("--level", type=float, required=True)
    p.add_argument("--rule", choices=["default", "qkv"], default="default")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    import omlx.oq as oq

    sens = {int(k): v for k, v in json.load(open(a.sensitivity)).items()}
    captured: dict = {}
    real_plan, real_unify = oq._build_quant_plan, oq._unify_shared_bits
    depth = [0]

    def unify_qkv(named_shapes, config, boost_map, fixed_overrides, base):
        groups: dict = {}
        for path, shape in named_shapes.items():
            g = oq._shared_bits_group(path, config)
            if g is not None and path not in fixed_overrides:
                groups.setdefault(g, []).append((path, shape))
        added = 0
        for members in groups.values():
            specs = [{**base, **boost_map.get(path, {})} for path, _ in members]
            ref = specs[max(range(len(members)), key=lambda k: _numel(members[k][1]))]
            for (path, shape), spec in zip(members, specs):
                if spec == ref:
                    continue
                added += 8 * (oq._tensor_quantized_bytes(shape, ref["bits"], ref["group_size"], ref["mode"])
                              - oq._tensor_quantized_bytes(shape, spec["bits"], spec["group_size"], spec["mode"]))
                boost_map[path] = dict(ref)
        return added

    def plan_wrapper(named_shapes, config, oq_level, *args, **kw):
        outermost = depth[0] == 0  # the MTP-head planner calls this function again for the backbone
        depth[0] += 1
        try:
            plan = real_plan(named_shapes, config, oq_level, *args, **kw)
        finally:
            depth[0] -= 1
        if outermost:
            captured.update(plan=plan, shapes=dict(named_shapes), config=config, level=oq_level)
            raise _Captured
        return plan

    oq._build_quant_plan = plan_wrapper
    if a.rule == "qkv":
        oq._unify_shared_bits = unify_qkv
    out = Path(tempfile.mkdtemp()) / "never-written"
    try:
        oq.quantize_oq_streaming(a.source, str(out), a.level if not float(a.level).is_integer() else int(a.level),
                                 preserve_mtp=True, enhanced=True, hadamard=True, imatrix_cache_path=a.imatrix,
                                 sensitivity_map_override=sens, trust_remote_code=True)
    except _Captured:
        pass
    finally:
        oq._build_quant_plan, oq._unify_shared_bits = real_plan, real_unify
    if not captured:
        print("planner did not reach the bit plan", file=sys.stderr)
        return 1
    plan, shapes, config, level = captured["plan"], captured["shapes"], captured["config"], captured["level"]
    config["_oq_boost_map"] = plan.boost_map
    rows, total = [], {"bytes": 0}
    for path, shape in sorted(shapes.items()):
        m = IN_PROJ.search(path)
        if not m:
            continue
        bits, gs, mode = oq._get_predicate_bits(f"{path}.weight", config, level, 64)
        nbytes = oq._tensor_quantized_bytes(tuple(shape), bits, gs, mode)
        rows.append({"layer": int(m.group(1)), "proj": m.group(2), "shape": list(shape), "bits": bits,
                     "group_size": gs, "mode": mode, "bytes": nbytes})
        total["bytes"] += nbytes
    # Every tensor the plan boosted, so two plans can be differenced over the whole model.
    full = {}
    for path, shape in shapes.items():
        bits, gs, mode = oq._get_predicate_bits(f"{path}.weight", config, level, 64)
        if bits is not None and len(shape) >= 2:
            full[path] = oq._tensor_quantized_bytes(tuple(shape), bits, gs, mode)
    json.dump({"level": level, "rule": a.rule, "effective_bpw": plan.effective_bpw, "boosts": len(plan.boost_map),
               "in_proj_bytes": total["bytes"], "planned_tensor_bytes": sum(full.values()), "rows": rows},
              open(a.out, "w"), indent=1)
    print(json.dumps({"effective_bpw": plan.effective_bpw, "boosts": len(plan.boost_map), "in_proj_rows": len(rows),
                      "in_proj_bytes": total["bytes"], "planned_tensor_bytes": sum(full.values())}))
    return 0


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


if __name__ == "__main__":
    sys.exit(main())
