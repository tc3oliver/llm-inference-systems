"""Compare a planned oQe quantization (plan_check.py output) with a published checkpoint, from safetensors headers and config.json only.

Usage: plan_diff.py PLAN.json CHECKPOINT_DIR OUT.json

For every planned tensor: quantized or not, and (bits, group, mode) from the checkpoint's config entry (the config's default
for tensors without one). Reports every disagreement, tensors only one side has, and counts by (bits, group, mode).
"""
import collections, glob, json, struct, sys

plan = json.load(open(sys.argv[1]))["tensors"]
d = sys.argv[2]
cfg = json.load(open(d + "/config.json"))["quantization"]
default = (cfg["bits"], cfg["group_size"], cfg.get("mode", "affine"))
keys = {}
for f in glob.glob(d + "/*.safetensors"):
    with open(f, "rb") as fh:
        h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    keys.update({k: v for k, v in h.items() if k != "__metadata__"})
have = {k[:-len(".scales")] for k in keys if k.endswith(".scales")}
have_w = {k[:-len(".weight")] for k in keys if k.endswith(".weight")}


def theirs(p):
    if p not in have: return None
    e = cfg.get(p)
    return [e["bits"], e["group_size"], e.get("mode", "affine")] if isinstance(e, dict) else list(default)


diff, same = [], collections.Counter()
for p, v in sorted(plan.items()):
    t = theirs(p)
    mine = None if v[0] is None else v
    if t == mine: same[str(mine)] += 1
    else: diff.append({"tensor": p, "plan": mine, "checkpoint": t, "in_checkpoint": p in have_w or p in have})
extra = sorted(k for k in have if k not in plan)
out = {"planned": len(plan), "agree": sum(same.values()), "agree_by_format": same, "disagree": diff, "quantized_in_checkpoint_not_planned": extra}
json.dump(out, open(sys.argv[3], "w"), indent=1)
print({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in out.items()})
for x in diff[:25]: print(x)
print("extra", extra[:10])
