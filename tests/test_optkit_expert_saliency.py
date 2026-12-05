import numpy as np
import pytest

from tools.optkit.expert_saliency import SaliencyStats, prune_plan, super_experts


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


def test_super_experts_need_p99_and_a_tenth_of_the_max():
    a = np.ones((10, 100))
    a[3, 7] = 500.0   # past P99 and past max/10
    a[4, 8] = 20.0    # past P99 (the 2nd-largest) but under max/10 = 50
    sup = super_experts(a)
    assert sup.sum() == 1 and sup[3, 7]


def test_prune_plan_skips_protected_and_breaks_ties_low_index():
    sal = np.array([[0.5, 0.1, 0.1, 0.9], [0.2, 0.2, 0.2, 0.2]])
    protect = np.array([[False, True, False, False], [False] * 4])
    plan = prune_plan(sal, protect, 0.5)
    assert plan == [[0, 2], [0, 1]]  # e1 is cheapest but protected; e2 then e0 (sorted); ties low index
    with pytest.raises(ValueError):
        prune_plan(sal, np.ones((2, 4), bool), 0.5)
