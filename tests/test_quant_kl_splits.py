import numpy as np

from tools.quant_kl import splits


def test_containment_exact_and_partial():
    a = np.arange(100)
    assert splits.containment(a, splits.grams(a)) == 1.0
    assert splits.containment(a, splits.grams(np.arange(1000, 1100))) == 0.0
    half = np.concatenate([np.arange(50), np.arange(500, 550)])  # shares the first 50 tokens: 38 of 88 windows
    assert abs(splits.containment(half, splits.grams(a)) - 38 / 88) < 1e-9
    assert splits.containment(np.arange(5), splits.grams(a)) == 0.0  # shorter than a window


def test_pages_are_disjoint_across_roles_and_stable():
    pages = {r: splits._pages("code", 5000, r) for r in splits.ROLES}
    assert not (set(pages["final"]) & set(pages["selection"]) | set(pages["final"]) & set(pages["calibration"])
                | set(pages["selection"]) & set(pages["calibration"]))
    assert pages == {r: splits._pages("code", 5000, r) for r in splits.ROLES}
