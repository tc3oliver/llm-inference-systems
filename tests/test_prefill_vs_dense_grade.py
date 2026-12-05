"""The prefill-vs-dense grader on synthetic rows (no measurement is implied)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "pvd", Path(__file__).resolve().parent.parent / "research-threads/qwen4-mac/scripts/grade/prefill_vs_dense.py")
pvd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pvd)


def rows(base, factor, tokens27=1000, tokens4=1050, length="1k"):
    out = []
    for arm in pvd.EXPECTED:
        t = base if arm.startswith("dense") else base * factor
        for rd in range(3):
            out.append({"cell": f"{arm}/{length}/cold", "repeat": rd, "ttft_s": t, "prefill_s": t,
                        "prompt_tokens": tokens27 if arm.startswith("dense") else tokens4,
                        "model_settings": dict(pvd.EXPECTED[arm])})
    return out


def test_bands():
    assert pvd.band(0.2, [0.2, 0.2, 0.2]) == "at least 2x faster"
    assert pvd.band(0.79, [0.79, 0.78, 0.8]) == "faster, by less than 2x"
    assert pvd.band(0.86, [0.86, 0.85, 0.87]) == "no meaningful difference"
    assert pvd.band(1.25, [1.25, 1.3, 1.2]).startswith("Qwen4 slower")
    assert pvd.band(0.5, [0.45, 0.5, 0.55]).startswith("no meaningful difference (paired")
    assert pvd.band(0.6, [0.6, 0.6]).startswith("no answer")
    assert pvd.band(0.45, [0.4, 0.4, 0.55]) == "no meaningful difference (paired R straddle the nearer threshold)"
    assert pvd.band(0.7, [0.7, 0.7, 0.85]).startswith("no meaningful difference (paired")
    assert pvd.band(0.49, [0.5, 0.52, 0.51]) == "no verdict"  # catch-all: no pair below the nearer threshold


def test_grade_ratios_and_validity():
    g = pvd.grade(rows(10.0, 0.2))
    c = g["cells"]["qwen4-oq4e vs dense27b-plain/1k"]
    assert abs(c["R"] - 0.2) < 1e-9 and c["verdict"] == "at least 2x faster" and c["like_for_like"]
    assert g["validity"]["1k"]["prod_ran_specprefill_eligible"] is False
    far = pvd.grade(rows(10.0, 0.2, tokens4=1300))["cells"]["qwen4-oq4h vs dense27b-prod/1k"]
    assert far["like_for_like"] is False


def test_invalid_when_settings_do_not_match():
    r = rows(10.0, 0.2)
    for x in r:
        if x["cell"].startswith("dense27b-prod"):
            x["model_settings"]["specprefill_enabled"] = False
    assert pvd.grade(r)["cells"]["qwen4-oq4e vs dense27b-prod/1k"]["verdict"].startswith("invalid")
