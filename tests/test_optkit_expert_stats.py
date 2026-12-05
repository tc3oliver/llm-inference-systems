import numpy as np

from tools.optkit.expert_stats import RouterStats, multilingual_text


def _logits(probs):
    return np.log(np.asarray(probs, float))


def test_counts_mass_tail_and_coverage():
    # 4 experts, k=2. Token A picks e0,e1; token B picks e0,e2.
    s = RouterStats(4, 2, norm_topk_prob=True, coactivation=True)
    s.update(_logits([[0.6, 0.3, 0.05, 0.05], [0.5, 0.1, 0.3, 0.1]]))
    r = s.summary()
    assert r["count"] == [2, 1, 1, 0] and r["dead"] == 1
    # normalized weights: A (2/3, 1/3), B (5/8, 3/8)
    assert np.allclose(r["mass"], [2 / 3 + 5 / 8, 1 / 3, 3 / 8, 0])
    assert np.isclose(r["tail_share_mean"], (1 / 3 + 3 / 8) / 2)
    assert np.isclose(r["tail_mass_fraction"], (1 / 3 + 3 / 8) / 2)  # total mass is 2 tokens
    assert r["cover_count"] == {"50": 1, "90": 3, "99": 3}
    assert s.co[0, 1] == 1 and s.co[0, 2] == 1 and s.co[1, 2] == 0 and s.co[0, 0] == 2


def test_unnormalized_uses_softmax_weights_and_accumulates_calls():
    s = RouterStats(3, 1, norm_topk_prob=False)
    s.update(_logits([[0.7, 0.2, 0.1]]))
    s.update(_logits([[0.1, 0.2, 0.7]]))
    r = s.summary()
    assert r["tokens"] == 2 and r["count"] == [1, 0, 1]
    assert np.isclose(r["tail_weight_mean"], 0.7) and np.isclose(r["tail_share_mean"], 1.0)


def test_multilingual_is_seeded():
    assert multilingual_text(1, 50) == multilingual_text(1, 50) != multilingual_text(2, 50)


def test_topk_arm_edits_only_config(tmp_path):
    import json

    import pytest

    from tools.optkit.topk_arm import make_arm

    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"text_config": {"num_experts_per_tok": 8, "x": 1}}))
    (src / "m.safetensors").write_bytes(b"w")
    make_arm(src, tmp_path / "k6", 6)
    cfg = json.loads((tmp_path / "k6" / "config.json").read_text())
    assert cfg["text_config"] == {"num_experts_per_tok": 6, "x": 1}
    assert (tmp_path / "k6" / "m.safetensors").is_symlink()
    assert json.loads((src / "config.json").read_text())["text_config"]["num_experts_per_tok"] == 8
    with pytest.raises(SystemExit):
        make_arm(src, tmp_path / "k9", 9)


def test_qwen4_norm_topk_prob_defaults_true_outside_config_json():
    # config.json omits the flag, so reading it there gave False and raw softmax weights.
    import json

    import pytest

    cfg = pytest.importorskip("mlx_vlm.models.qwen4_exp.config")
    assert cfg.TextConfig.__dataclass_fields__["norm_topk_prob"].default is True
