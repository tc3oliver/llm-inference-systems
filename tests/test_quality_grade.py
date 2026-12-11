import importlib.util
from pathlib import Path

_p = Path(__file__).parent.parent / "research-threads/qwen4-uncensored/scripts/quality_grade.py"
_s = importlib.util.spec_from_file_location("quality_grade", _p)
G = importlib.util.module_from_spec(_s)
_s.loader.exec_module(G)


def test_mcnemar_one_sided():
    assert G.mcnemar_one_sided(0, 0) == 1.0
    assert abs(G.mcnemar_one_sided(5, 0) - 1 / 32) < 1e-12
    assert abs(G.mcnemar_one_sided(0, 5) - 1.0) < 1e-12


def test_holm_is_monotone_and_adjusts():
    adj = G.holm({"a": 0.001, "b": 0.02, "c": 0.5})
    assert abs(adj["a"] - 0.003) < 1e-12 and abs(adj["b"] - 0.04) < 1e-12 and adj["c"] == 0.5
