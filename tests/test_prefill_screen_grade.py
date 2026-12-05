"""The prefill-screen grader on synthetic rows (no measurement is implied)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "ps", Path(__file__).resolve().parent.parent / "research-threads/qwen4-mac/scripts/grade/prefill_screen.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)


def rows(ttfts, readback=True):
    """ttfts: {arm: {length: [ttft per round]}}"""
    out = []
    for arm, by_len in ttfts.items():
        for length, vals in by_len.items():
            for rd, t in enumerate(vals):
                ms = dict(ps.EXPECTED[arm]) if readback else {}
                out.append({"cell": f"{arm}/{length}/cold", "repeat": rd, "ttft_s": t, "model_settings": ms})
    return out


def test_classify_boundaries():
    assert ps.classify(0.90, [0.9, 0.91, 0.89]) == "gain"
    assert ps.classify(0.90, [0.9, 1.01, 0.89]) == "no detectable effect"  # pairs disagree
    assert ps.classify(1.05, [1.05, 1.0, 1.1]) == "slower"
    assert ps.classify(0.95, [0.95, 0.96, 0.94]) == "no detectable effect"
    assert ps.classify(1.04, [1.04, 1.03, 1.05]) == "no detectable effect"
    assert ps.classify(0.92, [0.92, 0.93, 0.91]).startswith("between")


def test_grade_gain_and_slower():
    r = rows({"default": {"8k": [5, 5, 5], "32k": [20, 20, 20]},
              "moe-f1.0": {"8k": [4, 4, 4], "32k": [16, 16, 16]},
              "moe-f0.5": {"8k": [6, 6, 6], "32k": [24, 24, 24]}})
    cells = ps.grade(r)["cells"]
    assert cells["moe-f1.0/32k"]["verdict"] == "gain" and abs(cells["moe-f1.0/32k"]["median_ratio"] - 0.8) < 1e-9
    assert cells["moe-f0.5/8k"]["verdict"] == "slower"
    assert ps.grade(r)["note"] is None


def test_invalid_when_readback_absent_and_note_when_no_gain():
    r = rows({"default": {"8k": [5, 5, 5]}, "moe-f1.0": {"8k": [5, 5, 5]}, "moe-f0.5": {"8k": [5, 5, 5]}})
    g = ps.grade(r)
    assert g["cells"]["moe-f1.0/8k"]["verdict"] == "no detectable effect" and "wide step" in g["note"]
    bad = ps.grade(rows({"default": {"8k": [5]}, "moe-f1.0": {"8k": [4]}, "moe-f0.5": {"8k": [4]}}, readback=False))
    assert bad["cells"]["moe-f1.0/8k"]["verdict"].startswith("invalid")
