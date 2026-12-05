import numpy as np
import pytest

from tools.optkit.expert_saliency import SaliencyStats, norm_topk, prune_plan, super_experts


def _logits(probs):
    return np.log(np.asarray(probs, float))


def test_saliency_is_mean_weight_times_norm_over_routed_tokens():
    # 3 experts, k=2, unnormalized weights. Token A picks e0,e1; token B picks e0,e2.
    s = SaliencyStats(3, norm_topk_prob=False)
    s.update(_logits([[0.5, 0.3, 0.2], [0.6, 0.1, 0.3]]),
             [[0, 1], [0, 2]], [[2.0, 10.0], [4.0, 1.0]], [[1.0, 5.0], [3.0, 0.5]])
    r = s.summary()
    assert r["count"] == [2, 1, 1]
    assert np.allclose(r["saliency"], [(0.5 * 2 + 0.6 * 4) / 2, 0.3 * 10, 0.3 * 1])
    assert np.allclose(r["norm_mean"], [3.0, 10.0, 1.0])
    assert r["max_abs"] == [3.0, 5.0, 0.5]


def test_normalized_weights_and_unrouted_expert_scores_zero():
    s = SaliencyStats(3, norm_topk_prob=True)
    s.update(_logits([[0.6, 0.2, 0.2]]), [[0, 1]], [[1.0, 1.0]], [[1.0, 1.0]])
    s.update(_logits([[0.6, 0.2, 0.2]]), [[0, 1]], [[3.0, 1.0]], [[3.0, 1.0]])  # accumulates
    r = s.summary()
    assert np.allclose(r["saliency"], [(0.75 * 1 + 0.75 * 3) / 2, 0.25, 0.0])
    assert r["tokens"] == 2


def test_super_experts_need_p99_5_and_a_tenth_of_the_max():
    a = np.ones((10, 100))
    a[3, 7] = 500.0   # past P99.5 and past max/10
    a[4, 8] = 20.0    # past P99.5 (the 2nd-largest) but under max/10 = 50
    sup = super_experts(a)
    assert sup.sum() == 1 and sup[3, 7]


def test_prune_plan_skips_protected_and_breaks_ties_low_index():
    sal = np.array([[0.5, 0.1, 0.1, 0.9], [0.2, 0.2, 0.2, 0.2]])
    protect = np.array([[False, True, False, False], [False] * 4])
    plan = prune_plan(sal, protect, 0.5)
    assert plan == [[0, 2], [0, 1]]  # e1 is cheapest but protected; e2 then e0 (sorted); ties low index
    with pytest.raises(ValueError):
        prune_plan(sal, np.ones((2, 4), bool), 0.5)


def test_prune_experts_slices_expert_axis_only(tmp_path):
    import json
    import struct

    from tools.optkit.prune_experts import prune

    E, p = 4, "language_model.model.layers.0.mlp."
    ts = {  # name -> (dtype, shape, bytes)
        p + "gate.weight": ("F32", [E, 2], np.arange(8, dtype="<f4")),
        p + "switch_mlp.up_proj.weight": ("F32", [E, 1, 2], np.arange(8, dtype="<f4") + 100),
        p + "switch_mlp.up_proj.oqh_signs": ("F32", [2, E], np.arange(8, dtype="<f4") + 200),
        p + "shared_expert.up_proj.weight": ("F32", [E, 2], np.arange(8, dtype="<f4") + 300),
        "mtp.layers.0.mlp.gate.weight": ("F32", [E, 2], np.arange(8, dtype="<f4") + 400),
    }
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    hdr, off = {}, 0
    for k, (dt, sh, a) in ts.items():
        hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + a.nbytes]}
        off += a.nbytes
    hb = json.dumps(hdr).encode()
    with open(src / "m.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + b"".join(a.tobytes() for _, _, a in ts.values()))
    json.dump({"weight_map": {k: "m.safetensors" for k in ts}}, open(src / "model.safetensors.index.json", "w"))
    json.dump({"text_config": {"num_experts": E}}, open(src / "config.json", "w"))
    (src / "tokenizer.json").write_text("{}")
    kept, total = prune(src, dst, {"prune": [[1, 3]]})
    assert kept == 2 and json.load(open(dst / "config.json"))["text_config"]["num_experts"] == 2
    raw = (dst / "m.safetensors").read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    h = json.loads(raw[8 : 8 + n])
    get = lambda k: np.frombuffer(raw[8 + n + h[k]["data_offsets"][0] : 8 + n + h[k]["data_offsets"][1]], "<f4")
    assert h[p + "gate.weight"]["shape"] == [2, 2] and list(get(p + "gate.weight")) == [0, 1, 4, 5]
    assert list(get(p + "switch_mlp.up_proj.weight")) == [100, 101, 104, 105]
    assert h[p + "switch_mlp.up_proj.oqh_signs"]["shape"] == [2, E]  # not expert-indexed
    assert h[p + "shared_expert.up_proj.weight"]["shape"] == [E, 2]
    assert h["mtp.layers.0.mlp.gate.weight"]["shape"] == [E, 2]
    assert (dst / "tokenizer.json").is_symlink()
    assert json.load(open(dst / "model.safetensors.index.json"))["metadata"]["total_size"] == total


def test_norm_topk_defaults_true_when_config_omits_it():
    assert norm_topk({}) is True and norm_topk({"norm_topk_prob": False}) is False
