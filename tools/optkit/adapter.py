"""Map a checkpoint to model components with params and stored bytes.

Reads safetensors headers only (never weights). A new architecture is one
entry in ARCHS: an ordered (regex, component) table, first match wins.

Stored bytes are exact (header data_offsets). Params are exact only for
unquantized tensors; a quantized tensor's logical size is not recoverable from
its packed shape (bits and group size vary per tensor), so params for a
quantized checkpoint come from a BF16 `reference` checkpoint of the same
architecture and are null without one.
"""
import argparse
import glob
import json
import math
import os
import re
import struct
from collections import defaultdict

_L = r"^(?:model\.language_model|language_model\.model)\.layers\.(\d+)\."
_T = r"^(?:model\.language_model|language_model\.model)\."
QWEN4 = [
    (r"^mtp\.", "mtp"),
    (r"^(?:model\.visual|vision_tower)\.", "vision"),
    (r"^(?:language_model\.)?lm_head\.", "lm_head"),
    (_T + r"embed_tokens\.", "embed"),
    (_T + r"hyper_connection_mixer\.", "hc"),
    (_L + r"(?:attn|mlp)_hyper_connection\.", "hc"),
    (_L + r"linear_attn\.", "gdn"),
    (_L + r"self_attn\.", "attention"),
    (_L + r"ple\.", "ple"),
    (_L + r"mlp\.gate\.", "router"),
    (_L + r"mlp\.shared_expert", "shared_expert"),
    (_L + r"mlp\.(?:experts|switch_mlp)\.", "routed_experts"),
]
ARCHS = {"qwen4_moe": QWEN4}
_LAYER = re.compile(_L)


def read_headers(path):
    """Return {tensor_name: (dtype, shape, nbytes)} across all shards."""
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with open(f, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                a, b = v["data_offsets"]
                out[k] = (v["dtype"], tuple(v["shape"]), b - a)
    return out


def classify(name, table):
    for pat, comp in table:
        m = re.match(pat, name)
        if m:
            lm = _LAYER.match(name)
            return comp, int(lm.group(1)) if lm else None
    return "other", None


def breakdown(path, reference=None):
    """Per-component {bytes, params, tensors}, plus per-layer split."""
    cfg = json.load(open(os.path.join(path, "config.json")))
    table = ARCHS[cfg["model_type"]]
    tensors = read_headers(path)
    quantized = any(n.endswith(".scales") for n in tensors)
    comp = defaultdict(lambda: {"bytes": 0, "params": 0, "tensors": 0})
    layer = defaultdict(lambda: defaultdict(int))
    for n, (dt, shape, nb) in tensors.items():
        c, li = classify(n, table)
        comp[c]["bytes"] += nb
        comp[c]["tensors"] += 1
        if not quantized:
            comp[c]["params"] += math.prod(shape)
        if li is not None:
            layer[li][c] += nb
    if quantized:
        ref = breakdown(reference)["components"] if reference else {}
        for c in comp:
            comp[c]["params"] = ref.get(c, {}).get("params")
    total = sum(v["bytes"] for v in comp.values())
    return {"path": os.path.basename(os.path.normpath(path)), "quantized": quantized, "total_bytes": total,
            "components": dict(comp),
            "layers": {i: dict(v) for i, v in sorted(layer.items())}}


def _table(b):
    rows = [f"{'component':<16}{'tensors':>8}{'params':>16}{'GB':>9}{'%':>7}{'bits/param':>11}"]
    for c, v in sorted(b["components"].items(), key=lambda kv: -kv[1]["bytes"]):
        p = v["params"]
        bpp = f"{v['bytes'] * 8 / p:.2f}" if p else "n/a"
        rows.append(f"{c:<16}{v['tensors']:>8}{p if p is not None else 'n/a':>16}"
                    f"{v['bytes'] / 1e9:>9.3f}{100 * v['bytes'] / b['total_bytes']:>7.1f}{bpp:>11}")
    rows.append(f"{'total':<16}{'':>8}{'':>16}{b['total_bytes'] / 1e9:>9.3f}")
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--reference", help="BF16 checkpoint supplying params for a quantized one")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    b = breakdown(a.checkpoint, a.reference)
    print(json.dumps(b, indent=1) if a.json else _table(b))


if __name__ == "__main__":
    main()
