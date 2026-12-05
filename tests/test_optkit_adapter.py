import json
import struct

from tools.optkit.adapter import breakdown, classify, ARCHS


def _ckpt(tmp_path, name, tensors):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    hdr, off = {}, 0
    for k, (dt, shape, nb) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + nb]}
        off += nb
    raw = json.dumps(hdr).encode()
    (d / "m.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    return str(d)


def test_classify():
    t = ARCHS["qwen4_moe"]
    assert classify("model.language_model.layers.3.self_attn.q_proj.weight", t) == ("attention", 3)
    assert classify("language_model.model.layers.7.mlp.switch_mlp.up_proj.oqh_signs", t) == ("routed_experts", 7)
    assert classify("model.language_model.layers.7.mlp.experts.down_proj", t) == ("routed_experts", 7)
    assert classify("model.language_model.layers.7.mlp.shared_expert_gate.weight", t) == ("shared_expert", 7)
    assert classify("model.language_model.layers.7.mlp.gate.weight", t) == ("router", 7)
    assert classify("mtp.layers.0.mlp.gate.weight", t) == ("mtp", None)
    assert classify("model.visual.blocks.0.attn.qkv.weight", t) == ("vision", None)
    assert classify("surprise.weight", t) == ("other", None)


def test_dense_and_quantized_with_reference(tmp_path):
    bf = _ckpt(tmp_path, "bf", {
        "model.language_model.embed_tokens.weight": ("BF16", (10, 8), 160),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": ("BF16", (4, 8), 64),
        "lm_head.weight": ("BF16", (10, 8), 160),
    })
    q = _ckpt(tmp_path, "q", {
        "language_model.model.embed_tokens.weight": ("U32", (10, 1), 40),
        "language_model.model.embed_tokens.scales": ("BF16", (10, 1), 20),
        "language_model.model.layers.0.linear_attn.in_proj_z.weight": ("U32", (4, 1), 16),
        "language_model.model.layers.0.linear_attn.in_proj_z.scales": ("BF16", (4, 1), 8),
        "language_model.lm_head.weight": ("U32", (10, 1), 40),
    })
    b = breakdown(bf)
    assert b["components"]["embed"] == {"bytes": 160, "params": 80, "tensors": 1}
    assert b["layers"] == {0: {"gdn": 64}}
    nq = breakdown(q)
    assert nq["quantized"] and nq["components"]["embed"]["bytes"] == 60
    assert nq["components"]["embed"]["params"] is None
    rq = breakdown(q, reference=bf)
    assert rq["components"]["gdn"]["params"] == 32
    assert rq["components"]["lm_head"]["params"] == 80
    assert rq["total_bytes"] == 60 + 24 + 40
