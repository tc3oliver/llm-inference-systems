"""The context-sweep grader applies the rule predeclared in qsa-long-decode.md."""
import importlib.util
import pathlib

GRADER = (pathlib.Path(__file__).resolve().parent.parent
          / "research-threads/qwen4-mac/scripts/grade/context_sweep.py")
spec = importlib.util.spec_from_file_location("context_sweep_under_test", GRADER)
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

PROMPT = {"1k": 1133, "1.5k": 1700, "2.5k": 2800, "4k": 4400, "8k": 8475, "32k": 33460}


def rows(tps: dict, model="m", repeats=(0, 1, 2), prompt=None):
    prompt = prompt or PROMPT
    return [{"model_id": model, "cell": f"{k}/cold", "repeat": r, "decode_tps": v,
             "prompt_tokens": prompt[k], "output_tokens": 256}
            for r in repeats for k, v in tps.items()]


SMOOTH = {"1k": 117, "1.5k": 116, "2.5k": 115, "4k": 113, "8k": 106, "32k": 104}


def test_step_at_the_budget():
    g = cs.grade(rows({**SMOOTH, "2.5k": 110}))["m"]
    assert g["verdict"] == "step"
    assert abs(g["step"] - (116 / 110 - 1)) < 1e-9
    assert abs(g["share_of_1k_32k_drop"] - 6 / 13) < 1e-9


def test_smooth_decline():
    assert cs.grade(rows(SMOOTH))["m"]["verdict"] == "smooth"


def test_large_step_that_matches_the_drop_after_is_not_a_step():
    g = cs.grade(rows({**SMOOTH, "2.5k": 110, "4k": 104}))["m"]
    assert g["step"] >= 0.03 and g["verdict"] == "smooth"


def test_boundary_rows_on_the_wrong_side_are_invalid():
    prompt = {**PROMPT, "1.5k": 1800, "2.5k": 2050}   # 1800 + 256 > 2048; 2050 < 2052
    g = cs.grade(rows(SMOOTH, prompt=prompt))["m"]
    assert g["verdict"].startswith("no answer") and g["invalid"] == 6


def test_round_0_is_reported_separately():
    data = rows({**SMOOTH, "2.5k": 110}, repeats=(0,)) + rows(SMOOTH, repeats=(1, 2))
    g = cs.grade(data)["m"]
    assert g["without_round_0"]["verdict"] == "smooth"
    assert "without round 0 (diagnostic, not predeclared)" in cs.report({"m": g})


def test_missing_4k_is_no_answer():
    tps = {k: v for k, v in {**SMOOTH, "2.5k": 110}.items() if k != "4k"}
    assert cs.grade(rows(tps))["m"]["verdict"].startswith("no answer")
