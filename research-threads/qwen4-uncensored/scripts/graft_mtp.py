"""Build a BF16 source whose mtp.* tensors come from another checkpoint of the same model.

Usage: graft_mtp.py SOURCE_DIR DONOR_DIR OUT_DIR

Every file of SOURCE_DIR is symlinked into OUT_DIR except the shards that hold mtp.* tensors, which are rewritten with the
donor's tensors. Names, shapes and dtypes must match exactly or nothing is written. Only the mtp.* tensors change.
"""
import json, sys
from pathlib import Path
import mlx.core as mx

src, donor, out = (Path(p) for p in sys.argv[1:4])
idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
didx = json.loads((donor / "model.safetensors.index.json").read_text())["weight_map"]
mtp = {k for k in idx if k.startswith("mtp.")}
assert mtp and mtp == {k for k in didx if k.startswith("mtp.")}, "mtp tensor names differ"

new = {}
for shard in sorted({didx[k] for k in mtp}):
    for k, v in mx.load(str(donor / shard)).items():
        if k in mtp:
            new[k] = v
assert set(new) == mtp
out.mkdir(parents=True)
for f in src.iterdir():
    if f.name not in {idx[k] for k in mtp}:
        (out / f.name).symlink_to(f.resolve())
changed = {}
for shard in sorted({idx[k] for k in mtp}):
    w = mx.load(str(src / shard))
    for k in [k for k in w if k in mtp]:
        assert w[k].shape == new[k].shape and w[k].dtype == new[k].dtype, (k, w[k].shape, new[k].shape, w[k].dtype, new[k].dtype)
        changed[k] = bool(mx.any(w[k] != new[k]).item())
        w[k] = new[k]
    mx.save_safetensors(str(out / shard), w, metadata={"format": "pt"})
    print(shard, "rewritten", len(w), "tensors", flush=True)
print(json.dumps({"mtp_tensors": len(changed), "changed": sum(changed.values())}))
