import json
import os
import sys

import pytest

from tools.qwen4_profile import aggregate as agg
from tools.qwen4_profile import cli


def test_classify_backbone_components():
    c = agg.classify
    assert c("") == "total" and c("model") == "backbone" and c("lm_head") == "lm_head"
    assert c("model.embed_tokens") == "embedding"
    assert c("model.layers.7") == "layer_glue"
    assert c("model.layers.7.linear_attn") == "gdn"
    assert c("model.layers.7.self_attn") == "qsa_attention"
    assert c("model.layers.7.self_attn.indexer") == "qsa_indexer"
    assert c("model.layers.7.attn_hyper_connection") == "hc_attn"
    assert c("model.layers.7.mlp_hyper_connection") == "hc_mlp"
    assert c("model.hyper_connection_mixer") == "hc_final_mixer"
    assert c("model.layers.7.mlp") == "moe_block"
    assert c("model.layers.7.mlp.gate") == "router"
    assert c("model.layers.7.mlp.switch_mlp") == "routed_experts"
    assert c("model.layers.7.mlp.shared_expert") == "shared_expert"
    assert c("model.layers.7.mlp.shared_expert_gate") == "shared_expert"
    assert c("model.layers.1.ple") == "ple_layer"
    assert c("model.layers.1.ple.ple_embedding") == "ple_ngram_lookup"


def test_classify_does_not_wrap_leaves_or_unknown():
    # Wrapping projections would change which fused path engages; only coarse modules are wrapped.
    assert agg.classify("model.layers.7.mlp.switch_mlp.gate_proj") is None
    assert agg.classify("model.layers.7.self_attn.q_proj") is None
    assert agg.classify("vision_tower") is None


def test_classify_mtp_uses_backbone_rules_with_prefix():
    c = agg.classify
    assert c("mtp") == "mtp_head"
    assert c("mtp.layers.0") == "mtp_layer_glue"
    assert c("mtp.layers.0.self_attn") == "mtp_qsa_attention"
    assert c("mtp.layers.0.mlp.switch_mlp") == "mtp_routed_experts"
    assert c("mtp.hyper_connection_mixer") == "mtp_hc_final_mixer"
    assert c("mtp.fc_hidden") is None


def test_pattern_collapses_layer_indices():
    assert agg.pattern_of("model.layers.12.mlp.gate") == "model.layers.*.mlp.gate"
    assert agg.pattern_of("model.layers.3") == "model.layers.*"


def _frames(rec, spec):
    """spec: (name, comp, incl_ns, [children]) trees, entered depth-first."""
    name, comp, incl, kids = spec
    rec.enter()
    for k in kids:
        _frames(rec, k)
    rec.exit(name, comp, "Cls", incl)


def test_exclusive_is_inclusive_minus_wrapped_children_and_sums_to_root():
    rec = agg.Recorder()
    tree = ("", "total", 1000, [
        ("model", "backbone", 900, [
            ("model.layers.0", "layer_glue", 600, [
                ("model.layers.0.linear_attn", "gdn", 300, []),
                ("model.layers.0.mlp", "moe_block", 200, [
                    ("model.layers.0.mlp.gate", "router", 50, [])]),
            ]),
        ]),
        ("lm_head", "lm_head", 40, []),
    ])
    _frames(rec, tree)
    ex = {k: v.excl_ns for k, v in rec.by_component.items()}
    assert ex == {"total": 60, "backbone": 300, "layer_glue": 100, "gdn": 300,
                  "moe_block": 150, "router": 50, "lm_head": 40}
    assert sum(ex.values()) == 1000
    assert rec.depth() == 0
    assert rec.by_layer[(0, "gdn")] == 300


def test_reentrant_module_counts_each_call_but_exclusive_stays_consistent():
    # An HC module that calls itself again after applying a pending write.
    rec = agg.Recorder()
    _frames(rec, ("", "total", 100, [("h", "hc_attn", 80, [("h", "hc_attn", 50, [])])]))
    s = rec.by_component["hc_attn"]
    assert s.calls == 2 and s.excl_ns == 80
    assert sum(v.excl_ns for v in rec.by_component.values()) == 100


def test_summarize_reports_never_called_and_is_json_serialisable():
    rec = agg.Recorder()
    _frames(rec, ("", "total", 100, [("model.layers.0.mlp.gate", "router", 40, [])]))
    registered = {"": "total", "model.layers.0.mlp.gate": "router",
                  "model.layers.0.self_attn.indexer": "qsa_indexer",
                  "model.layers.1.self_attn.indexer": "qsa_indexer",
                  "mtp.layers.0.mlp.gate": "mtp_router"}
    out = agg.summarize(rec, passes=2, registered=registered, tokens_per_pass=1,
                        scope={"total", "router", "qsa_indexer"})
    assert out["exclusive_sums_to_total"] is True
    assert out["wall_ms_per_pass"] == pytest.approx(100 / 2 / 1e6)
    assert out["components"]["router"]["excl_share"] == pytest.approx(0.4)
    assert out["never_called"] == [{
        "module": "model.layers.*.self_attn.indexer", "component": "qsa_indexer", "count": 2,
        "meaning": out["never_called"][0]["meaning"]}]
    json.dumps(out)


def test_real_checkpoint_needs_explicit_flag():
    with pytest.raises(SystemExit) as e:
        cli.main(["--checkpoint", "some-dir"])
    assert "--allow-real-model" in str(e.value)


# ---- needs mlx and an oMLX checkout (set OMLX_SRC) --------------------------------
@pytest.fixture(scope="module")
def mlx_env():
    pytest.importorskip("mlx.core")
    if os.environ.get("OMLX_SRC"):
        sys.path.insert(0, os.environ["OMLX_SRC"])
    pytest.importorskip("omlx.patches.mlx_vlm_qwen4_exp_compat")
    pytest.importorskip("mlx_vlm")


@pytest.fixture(scope="module")
def tiny_result(mlx_env):
    from tools.qwen4_profile import profiler, tiny

    lm, cfg = tiny.build(layers=4, with_mtp=True)
    before = {c: c.__dict__.get("__call__") for c in
              {type(m) for _, m in lm.named_modules() if agg.classify(_) is not None}}
    types_before = {n: type(m) for n, m in lm.named_modules()}
    res = profiler.run_profile(lm, contexts=[32, 96], chunk=32, decode_steps=2, warmup=1,
                               vocab=cfg.text_config.vocab_size, mtp=True)
    return lm, res, before, types_before


def test_tiny_run_shape_and_exclusive_accounting(tiny_result):
    _, res, _, _ = tiny_result
    names = [p["name"] for p in res["phases"]]
    assert names == ["prefill_chunk@32", "decode@32", "mtp_draft@32",
                     "prefill_chunk@96", "decode@96", "mtp_draft@96"]
    for p in res["phases"]:
        assert "error" not in p, p
        if p["kind"] != "mtp_draft":
            assert p["exclusive_sums_to_total"] is True
            comps = p["components"]
            for need in ("gdn", "qsa_attention", "hc_attn", "hc_mlp", "router",
                         "routed_experts", "shared_expert", "lm_head", "embedding",
                         "ple_ngram_lookup", "moe_block"):
                assert need in comps, need
            assert sum(c["excl_share"] for c in comps.values()) == pytest.approx(1.0, abs=1e-6)
    mtp = [p for p in res["phases"] if p["kind"] == "mtp_draft"][0]
    assert "mtp_head" in mtp["components"] and "mtp_qsa_attention" in mtp["components"]


def test_tiny_run_reports_which_path_ran(tiny_result):
    _, res, _, _ = tiny_result
    by = {p["name"]: p for p in res["phases"]}
    # Context 96 exceeds the tiny QSA budget (64): the gathered route must be reported.
    assert "Qwen4ExpAttention._gathered_text_prefill" in by["prefill_chunk@96"]["paths"]
    assert "Qwen4ExpAttention._gathered_text_decode" in by["decode@96"]["paths"]
    # Below the budget it is plain attention and the indexer module is never called.
    assert "Qwen4ExpAttention._gathered_text_decode" not in by["decode@32"]["paths"]
    never = {n["module"] for n in by["decode@96"]["never_called"]}
    assert "model.layers.*.self_attn.indexer" in never


def test_wrapping_leaves_no_trace(tiny_result):
    lm, _, before, types_before = tiny_result
    for cls, saved in before.items():
        assert cls.__dict__.get("__call__") is saved
    assert {n: type(m) for n, m in lm.named_modules()} == types_before


def test_output_has_no_machine_paths_and_overhead_is_reported(tiny_result):
    _, res, _, _ = tiny_result
    text = json.dumps(res)
    assert "/Users" not in text and "/Volumes" not in text
    o = res["overhead"]
    assert o["eval_roundtrip_floor_us"] > 0 and "identity_wrapper_us_per_call" in o
    decode = [p for p in res["phases"] if p["kind"] == "decode"][0]
    assert decode["unprofiled_ms_per_step"] > 0 and decode["measured_overhead_ratio"] > 0
