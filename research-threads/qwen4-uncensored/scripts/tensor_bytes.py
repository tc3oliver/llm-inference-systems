"""Bytes per tensor group and per decoded token, from safetensors headers and config.json only (no weights are read).

Usage: tensor_bytes.py OUT.json LABEL=DIR [LABEL=DIR ...]

Groups: routed experts, shared expert, attention, GDN, hyper-connection, router, embedding, lm_head, n-gram (PLE)
table, other PLE tensors, vision, MTP head. "Active bytes per token" is the MTP-off decode read: 8/256 of the routed
experts plus every dense group, without the embedding row, the PLE table, vision and the MTP head. Also records the
format of each routed-expert tensor (oQ4e: affine bits and group; oQh: rotated bits, group and block).
"""
import collections, json, struct, sys
from pathlib import Path


def group(k):
    if k.startswith("mtp.") or ".mtp." in k: return "mtp"
    if "vision" in k or "visual" in k: return "vision"
    if "ngram_embedding" in k: return "ple_table"
    if "ple_embedding" in k or ".ple." in k: return "ple_other"
    if "hyper_connection" in k: return "hc"
    if "shared_expert" in k: return "shared_expert"
    if "switch_mlp" in k or "mlp.experts" in k: return "routed_experts"
    if ".mlp.gate" in k: return "router"
    if "linear_attn" in k: return "gdn"
    if "self_attn" in k: return "attention"
    if "embed_tokens" in k: return "embed"
    if "lm_head" in k: return "lm_head"
    return "other"


def headers(d):
    out = {}
    for f in sorted(Path(d).glob("*.safetensors")):
        with open(f, "rb") as fh:
            h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        out.update({k: v for k, v in h.items() if k != "__metadata__"})
    return out


def expert_formats(cfg):
    oqh = (cfg.get("omlx_oqh") or {}).get("tensors", {})
    q = cfg["quantization"]
    c = collections.Counter()
    if oqh:
        for k, v in oqh.items():
            if "switch_mlp" in k:
                c[f"oqh bits={v['bits']} group={v.get('group_size')} block={v['block']} {k.rsplit('.', 1)[-1]}"] += 1
    else:
        for k in {k.rsplit(".", 1)[0] for k in headers_keys if "switch_mlp" in k and k.endswith(".scales") and not k.startswith("mtp.")}:
            v = q.get(k) if isinstance(q.get(k), dict) else q
            c[f"affine bits={v['bits']} group={v['group_size']} {k.rsplit('.', 1)[-1]}"] += 1
    return dict(sorted(c.items()))


result = {}
for arg in sys.argv[2:]:
    label, _, d = arg.partition("=")
    h = headers(d)
    headers_keys = list(h)
    cfg = json.loads((Path(d) / "config.json").read_text())
    g = collections.Counter()
    for k, v in h.items():
        g[group(k)] += v["data_offsets"][1] - v["data_offsets"][0]
    active = sum(v * 8 / 256 if k == "routed_experts" else v for k, v in g.items()
                 if k not in ("ple_table", "vision", "embed", "mtp", "ple_other"))
    result[label] = {"bytes_by_group": dict(sorted(g.items())), "active_bytes_per_token": round(active),
                     "routed_expert_formats": expert_formats(cfg)}
Path(sys.argv[1]).write_text(json.dumps(result, indent=1) + "\n")
