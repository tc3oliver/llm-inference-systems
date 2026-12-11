"""Stored size of mixed-precision arms from checkpoint headers (no weights read).

    python -I mixed_sizes.py BASE OUT.json

An arm replaces the quantized tensors of BASE whose path matches a regex, taking the three arrays from a donor checkpoint or, for round-to-nearest arms, computing the
bytes of a fresh quantization at (bits, group). Size = BASE total minus the replaced tensors' bytes plus their new bytes. The arm table is below; edit it with the arms.
"""
import glob, json, re, struct, sys
from pathlib import Path

base = Path(sys.argv[1])
M = Path.home() / "Developer/scratch/qu-run/mixed"
EXP = r"^language_model\.model\.layers\.\d+\.mlp\.switch_mlp"
D5, D32, D128 = (M / "donors" / n for n in ("D5-g64", "D4-g32", "D4-g128"))
ARMS = {
    "exp-down5": [(EXP + r"\.down_proj$", D5)],
    "exp-gu5": [(EXP + r"\.(gate|up)_proj$", D5)],
    "exp-g32": [(EXP + r"\.(gate|up|down)_proj$", D32)],
    "exp-g128": [(EXP + r"\.(gate|up|down)_proj$", D128)],
    "exp-gu128": [(EXP + r"\.(gate|up)_proj$", D128)],
    "exp-gu128-d5": [(EXP + r"\.(gate|up)_proj$", D128), (EXP + r"\.down_proj$", D5)],
    "ple5": [(r"ngram_embedding\.shards\.\d+$", ("rtn", 5, 32))],
    "ple3": [(r"ngram_embedding\.shards\.\d+$", ("rtn", 3, 32))],
    "down5-b0": [(EXP.replace(r"\d+", r"\d") + r"\.down_proj$", D5)],
    "down5-b1": [(EXP.replace(r"\d+", r"1\d") + r"\.down_proj$", D5)],
    "down5-b2": [(EXP.replace(r"\d+", r"2\d") + r"\.down_proj$", D5)],
    "down5-b3": [(EXP.replace(r"\d+", r"3\d") + r"\.down_proj$", D5)],
    "gu32-b0": [(EXP.replace(r"\d+", r"\d") + r"\.(gate|up)_proj$", D32)],
    "gu128-b0": [(EXP.replace(r"\d+", r"\d") + r"\.(gate|up)_proj$", D128)],
    "gu32-b1": [(EXP.replace(r"\d+", r"1\d") + r"\.(gate|up)_proj$", D32)],
    "gu128-b1": [(EXP.replace(r"\d+", r"1\d") + r"\.(gate|up)_proj$", D128)],
    "gu32-b2": [(EXP.replace(r"\d+", r"2\d") + r"\.(gate|up)_proj$", D32)],
    "gu128-b2": [(EXP.replace(r"\d+", r"2\d") + r"\.(gate|up)_proj$", D128)],
    "gu32-b3": [(EXP.replace(r"\d+", r"3\d") + r"\.(gate|up)_proj$", D32)],
    "gu128-b3": [(EXP.replace(r"\d+", r"3\d") + r"\.(gate|up)_proj$", D128)],
    "head8": [(r"language_model\.lm_head$", ("rtn", 8, 64))],
    "head4": [(r"language_model\.lm_head$", ("rtn", 4, 64))],
}


def sizes(d):
    """tensor path -> stored bytes (weight + scales + biases), from safetensors headers."""
    out = {}
    for f in glob.glob(str(d / "model-*.safetensors")):
        with open(f, "rb") as fh:
            h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        for k, v in h.items():
            if k != "__metadata__":
                p = re.sub(r"\.(weight|scales|biases)$", "", k) if k.endswith((".weight", ".scales", ".biases")) and k.rsplit(".", 1)[0] + ".scales" in h else k
                out[p] = out.get(p, 0) + v["data_offsets"][1] - v["data_offsets"][0]
    return out


def rtn_bytes(base_t, shape_k, bits, group, rows_total):
    return rows_total * shape_k * bits // 8 + 2 * 2 * rows_total * (shape_k // group)


bs = sizes(base)
total = sum(bs.values())
cfg = json.loads((base / "config.json").read_text())
q = cfg.get("quantization_config") or cfg["quantization"]
res = {"oQ4e": total}
for arm, sets in ARMS.items():
    t = total
    for rx, src in sets:
        hit = [p for p in bs if re.search(rx, p) and not p.startswith("mtp")]
        if isinstance(src, tuple):
            _, bits, group = src
            for p in hit:
                c = q.get(p, {"bits": q["bits"], "group_size": q["group_size"]})
                # elements of the tensor from its base size: bytes = n*(bits + 32/group)/8
                n = bs[p] * 8 / (c["bits"] + 32 / c["group_size"])
                t += int(n * (bits + 32 / group) / 8) - bs[p]
        else:
            ds = sizes(src)
            t += sum(ds[p] - bs[p] for p in hit)
    res[arm] = t
json.dump({"base_bytes": total, "arms": res, "pct_vs_oQ4e": {k: round(100 * (v / total - 1), 3) for k, v in res.items()}}, open(sys.argv[2], "w"), indent=1)
for k, v in res.items():
    print(f"{k:14s} {v:>16,d} {100 * (v / total - 1):+7.3f}%")
