import pytest

from tools.optkit.task_quality import ols, wilson


def test_wilson_known_values():
    lo, hi = wilson(190, 200)
    assert (round(lo, 3), round(hi, 3)) == (0.91, 0.973)  # the oQ4h-hc8 tools row


def test_ols_recovers_line():
    a, b = ols([0.0, 0.1, 0.2], [0.95, 0.9, 0.85])
    assert a == pytest.approx(0.95) and b == pytest.approx(-0.5)
