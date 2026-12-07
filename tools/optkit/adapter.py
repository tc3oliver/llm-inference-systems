"""Map a checkpoint to model components with params and stored bytes.

Reads safetensors headers and config.json only (never weights). An architecture is one
entry in ARCHS, an ordered (regex, component) table where the first match wins, keyed by
config `model_type`; `register` adds one.

Stored bytes are exact (header data_offsets). Params are exact for unquantized tensors and
for quantized tensors whose bit width the config states (`quantization` per module or
global, or `omlx_oqh`) and whose scales shape agrees with it; otherwise a quantized
tensor's logical size is not recoverable from its packed shape and a `reference` BF16
checkpoint of the same architecture supplies the component's params. A component with
neither is null, never 0.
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
_MTP = r"^(?:language_model\.)?mtp\."
_VIS = r"^(?:model\.visual|vision_tower)\."
_HEAD = r"^(?:language_model\.)?lm_head\."
QWEN4 = [
    (_MTP, "mtp"),
    (_VIS, "vision"),
    (_HEAD, "lm_head"),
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
# Qwen3.5 / 3.6 / 3.8 text decoders: GDN + full attention, dense or MoE MLP, norms listed apart.
QWEN35 = [
    (_MTP, "mtp"),
    (_VIS, "vision"),
    (_HEAD, "lm_head"),
    (_T + r"embed_tokens\.", "embed"),
    (_L + r"linear_attn\.", "gdn"),
    (_L + r"self_attn\.", "attention"),
    (_L + r"mlp\.gate\.", "router"),
    (_L + r"mlp\.shared_expert", "shared_expert"),
    (_L + r"mlp\.(?:experts|switch_mlp)\.", "routed_experts"),
    (_L + r"mlp\.(?:gate|up|down)_proj\.", "mlp"),
    (_L + r"(?:input|post_attention)_layernorm\.", "norm"),
    (_T + r"norm\.", "norm"),
]
ARCHS = {"qwen4_moe": QWEN4, "qwen3_5": QWEN35, "qwen3_5_moe": QWEN35}


def register(model_type, table):
    """Add an architecture: an ordered (regex, component) list under its config model_type."""
    ARCHS[model_type] = table


_LAYER = re.compile(_L)
_SIDE = (".scales", ".biases", ".oqh_scales", ".oqh_biases", ".oqh_signs")


def require_arch(path, allowed, tool):
    """Exit early, naming the tool and the model_type, when a tool written for `allowed` architectures meets another."""
    mt = json.load(open(os.path.join(path, "config.json")))["model_type"]
    if mt not in allowed:
        raise SystemExit(f"{tool} supports model_type {sorted(allowed)}; {os.path.basename(os.path.normpath(path))} is {mt!r}")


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


def _bits(mod, cfg):
    """(bits, group_size) the config states for module `mod`, or None."""
    oqh = (cfg.get("omlx_oqh") or {}).get("tensors") or {}
    if mod in oqh:
        return oqh[mod].get("bits"), oqh[mod].get("group_size")
    q = cfg.get("quantization") or cfg.get("quantization_config") or {}
    e = q.get(mod) if isinstance(q.get(mod), dict) else q
    return (e.get("bits"), e.get("group_size")) if e.get("bits") else None


def tensor_params(name, tensors, cfg):
    """Logical parameter count of one tensor: 0 for quantization siblings, None if undeterminable."""
    dt, shape, _ = tensors[name]
    if name.endswith(_SIDE):
        return 0
    mod = name[: -len(".weight")] if name.endswith(".weight") else None
    scales = tensors.get(f"{mod}.scales") or tensors.get(f"{mod}.oqh_scales") if mod else None
    if scales is None:
        return math.prod(shape)
    bg = _bits(mod, cfg)
    if not bg or not bg[0] or dt != "U32":
        return None
    bits, group = bg
    logical_in = shape[-1] * 32 // bits
    if group and scales[1][-1] * group != logical_in:
        return None  # the config's bits disagree with the scales shape
    return math.prod(shape[:-1]) * logical_in


def breakdown(path, reference=None):
    """Per-component {bytes, params, tensors}, plus per-layer split."""
    cfg = json.load(open(os.path.join(path, "config.json")))
    mt = cfg["model_type"]
    if mt not in ARCHS:
        raise SystemExit(f"no adapter table for model_type {mt!r}; known: {sorted(ARCHS)} (register one)")
    table = ARCHS[mt]
    tensors = read_headers(path)
    quantized = any(n.endswith(".scales") for n in tensors)
    comp = defaultdict(lambda: {"bytes": 0, "params": 0, "tensors": 0})
    layer = defaultdict(lambda: defaultdict(int))
    for n, (dt, shape, nb) in tensors.items():
        c, li = classify(n, table)
        comp[c]["bytes"] += nb
        comp[c]["tensors"] += 1
        p = tensor_params(n, tensors, cfg)
        comp[c]["params"] = None if p is None or comp[c]["params"] is None else comp[c]["params"] + p
        if li is not None:
            layer[li][c] += nb
    if quantized and reference:
        ref = breakdown(reference)["components"]
        for c in comp:
            if comp[c]["params"] is None:
                comp[c]["params"] = ref.get(c, {}).get("params")
    total = sum(v["bytes"] for v in comp.values())
    tc = cfg.get("text_config", cfg)
    return {"path": os.path.basename(os.path.normpath(path)), "model_type": mt, "quantized": quantized,
            "tied_lm_head": tc.get("tie_word_embeddings"), "total_bytes": total,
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
