"""Compare two checkpoints tensor by tensor from the safetensors files: bytes of every tensor, grouped.

Usage: donor_check.py BASELINE_DIR DONOR_DIR OUT.json

A tensor is routed-expert (decoder layers' mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}) or other. The pass condition for a donor is that
every non-expert tensor, MTP experts included, is byte-identical to the baseline's and the tensor sets match outside the expert tensors.
"""
import glob, json, re, struct, sys, hashlib

EXPERT = re.compile(r"^language_model\.model\.layers\.\d+\.mlp\.switch_mlp\.(gate|up|down)_proj\.(weight|scales|biases)$")


def tensors(d):
    out = {}
    for f in sorted(glob.glob(d + "/*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
            for k, v in h.items():
                if k == "__metadata__": continue
                a, b = v["data_offsets"]
                fh.seek(8 + n + a)
                out[k] = (v["dtype"], tuple(v["shape"]), hashlib.sha256(fh.read(b - a)).hexdigest())
    return out


A, B = tensors(sys.argv[1]), tensors(sys.argv[2])
other = {k for k in set(A) | set(B) if not EXPERT.match(k)}
res = {"other_total": len(other), "other_only_in_baseline": sorted(k for k in other if k not in B), "other_only_in_donor": sorted(k for k in other if k not in A),
       "other_differ": sorted(k for k in other if k in A and k in B and A[k] != B[k]),
       "expert_tensors_baseline": sum(1 for k in A if EXPERT.match(k)), "expert_tensors_donor": sum(1 for k in B if EXPERT.match(k)),
       "expert_formats_donor": sorted({(v[0], v[1][-1]) for k, v in B.items() if EXPERT.match(k) and k.endswith(".scales")})[:6]}
res["pass"] = not (res["other_only_in_baseline"] or res["other_only_in_donor"] or res["other_differ"])
json.dump(res, open(sys.argv[3], "w"), indent=1)
print({k: (len(v) if isinstance(v, list) else v) for k, v in res.items()})
