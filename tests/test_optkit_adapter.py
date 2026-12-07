import json
import struct

import pytest

from tools.optkit.adapter import ARCHS, breakdown, classify, register


def _ckpt(tmp_path, name, tensors, cfg=None):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", **(cfg or {})}))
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
        "language_model.lm_head.scales": ("BF16", (10, 1), 20),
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
    assert rq["total_bytes"] == 60 + 24 + 40 + 20


L = "language_model.model.layers.0."


def test_qwen35_dense_and_moe_components():
    t = ARCHS["qwen3_5"]
    assert ARCHS["qwen3_5_moe"] is t
    assert classify(L + "mlp.down_proj.weight", t) == ("mlp", 0)
    assert classify(L + "mlp.gate.weight", t) == ("router", 0)
    assert classify(L + "mlp.switch_mlp.up_proj.weight", t) == ("routed_experts", 0)
    assert classify(L + "mlp.shared_expert_gate.weight", t) == ("shared_expert", 0)
    assert classify(L + "linear_attn.in_proj_qkv.weight", t) == ("gdn", 0)
    assert classify(L + "input_layernorm.weight", t) == ("norm", 0)
    assert classify("language_model.model.norm.weight", t) == ("norm", None)
    assert classify("language_model.mtp.layers.0.mlp.gate.weight", t) == ("mtp", None)
    assert classify("vision_tower.blocks.0.attn.qkv.weight", t) == ("vision", None)


def test_params_from_config_bits_without_a_reference(tmp_path):
    # 8 rows x 128 inputs at 4 bits: 8 x 16 packed words; group 64 gives 2 scale groups per row
    q = _ckpt(tmp_path, "q", {
        L + "mlp.down_proj.weight": ("U32", (8, 16), 512),
        L + "mlp.down_proj.scales": ("BF16", (8, 2), 32),
        L + "mlp.down_proj.biases": ("BF16", (8, 2), 32),
        L + "input_layernorm.weight": ("BF16", (128,), 256),
    }, {"model_type": "qwen3_5", "quantization": {"group_size": 64, "bits": 4}})
    c = breakdown(q)["components"]
    assert c["mlp"]["params"] == 8 * 128 and c["norm"]["params"] == 128 and c["mlp"]["bytes"] == 576


def test_per_module_bits_override_and_inconsistent_scales_give_null(tmp_path):
    t = {L + "mlp.up_proj.weight": ("U32", (8, 24), 768), L + "mlp.up_proj.scales": ("BF16", (8, 2), 32)}
    ok = _ckpt(tmp_path, "ok", t, {"model_type": "qwen3_5", "quantization": {
        "group_size": 64, "bits": 4, L + "mlp.up_proj": {"bits": 6, "group_size": 64}}})
    assert breakdown(ok)["components"]["mlp"]["params"] == 8 * 128
    bad = _ckpt(tmp_path, "bad", t, {"model_type": "qwen3_5", "quantization": {"group_size": 64, "bits": 4}})
    assert breakdown(bad)["components"]["mlp"]["params"] is None


def test_unknown_model_type_names_the_registry_and_register_adds_one(tmp_path):
    d = _ckpt(tmp_path, "u", {"w.weight": ("BF16", (2, 2), 8)}, {"model_type": "toy"})
    with pytest.raises(SystemExit, match="toy"):
        breakdown(d)
    register("toy", [(r"^w\.", "head")])
    assert breakdown(d)["components"]["head"]["params"] == 4
    ARCHS.pop("toy")


def test_tied_head_is_reported_and_absent_component_is_not_zero(tmp_path):
    d = _ckpt(tmp_path, "t", {"language_model.model.embed_tokens.weight": ("BF16", (4, 2), 16)},
              {"model_type": "qwen3_5", "tie_word_embeddings": True})
    b = breakdown(d)
    assert b["tied_lm_head"] is True and "lm_head" not in b["components"]
