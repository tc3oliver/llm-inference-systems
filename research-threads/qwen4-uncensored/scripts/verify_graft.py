"""Prove a grafted checkpoint differs from its source only in mtp.* tensors, and that those equal the donor's, byte for byte.

Usage: verify_graft.py GRAFT_DIR SOURCE_DIR DONOR_DIR   (prints counts as JSON; exits nonzero on any violation)

Checks: same file set; every non-safetensors file and every shard without mtp.* is the same file as in SOURCE; for every tensor in every
shard, name, dtype, shape and raw bytes equal SOURCE's if the name is not mtp.*, and DONOR's if it is; the weight_map is unchanged.
"""
import json, mmap, struct, sys
from pathlib import Path

graft, src, donor = (Path(p) for p in sys.argv[1:4])


def tensors(path):
    f = open(path, "rb"); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    n = struct.unpack("<Q", m[:8])[0]; h = json.loads(m[8:8 + n]); h.pop("__metadata__", None)
    return m, 8 + n, h


def raw(t, name):
    m, base, h = t; a, b = h[name]["data_offsets"]; return m[base + a:base + b]


idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
didx = json.loads((donor / "model.safetensors.index.json").read_text())["weight_map"]
assert json.loads((graft / "model.safetensors.index.json").read_text())["weight_map"] == idx, "weight_map changed"
assert {p.name for p in graft.iterdir()} == {p.name for p in src.iterdir()}, "file set differs"
mtp_shards = {idx[k] for k in idx if k.startswith("mtp.")}
res = {"files_same": 0, "shards_rewritten": len(mtp_shards), "non_mtp_tensors_identical": 0, "mtp_tensors_equal_donor": 0, "mtp_tensors_differ_from_source": 0}
for p in src.iterdir():
    if p.name.endswith(".safetensors") and p.name in mtp_shards:
        continue
    assert (graft / p.name).resolve() == p.resolve(), p.name
    res["files_same"] += 1
for shard in sorted(mtp_shards):
    g, s = tensors(graft / shard), tensors(src / shard)
    assert set(g[2]) == set(s[2]), shard
    dt = {}
    for k in g[2]:
        assert g[2][k]["dtype"] == s[2][k]["dtype"] and g[2][k]["shape"] == s[2][k]["shape"], k
        if k.startswith("mtp."):
            d = dt.setdefault(didx[k], tensors(donor / didx[k]))
            assert raw(g, k) == raw(d, k), k
            res["mtp_tensors_equal_donor"] += 1
            res["mtp_tensors_differ_from_source"] += raw(g, k) != raw(s, k)
        else:
            assert raw(g, k) == raw(s, k), k
            res["non_mtp_tensors_identical"] += 1
print(json.dumps(res))
