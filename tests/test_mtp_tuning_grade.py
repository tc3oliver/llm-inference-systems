"""The MTP tuning grader applies the rules mtp-tuning.md predeclared (synthetic rows)."""
import importlib.util
import pathlib

import pytest

path = pathlib.Path(__file__).resolve().parents[1] / "research-threads/qwen4-mac/scripts/grade/mtp_tuning.py"
spec = importlib.util.spec_from_file_location("mtp_tuning_grade", path)
grader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grader)


def rows(tps, accept):
    """tps/accept: functions (arm, kind, round) -> value."""
    out = []
    for a in grader.ARMS:
        for k in grader.KINDS:
            for n in grader.ROUNDS:
                out.append({
                    "exp": grader.EXP, "cell": f"{a}/{k}/1k", "repeat": n, "decode_tps": tps(a, k, n),
                    "mtp": {"accept_rate": None if a == "off" else accept(a, k, n)},
                })
    return out


def flat(arm_tps):
    return lambda a, k, n: arm_tps.get(a, 100.0)


def test_incomplete_is_reported():
    data = rows(flat({}), lambda a, k, n: 0.7)[:-1]
    result = grader.grade(grader.load(data))
    assert result["complete"] is False and result["missing"] == [["adapt3", "prose", 3]]


def test_clear_win_on_prose_is_a_verdict():
    result = grader.grade(grader.load(rows(flat({"fixed1": 110.0, "adapt2": 114.0}), lambda a, k, n: 0.7)))
    assert result["beats_fixed1"]["adapt2/prose"]["beats"] is True
    assert result["verdict"] == {"prose_arms_beating_fixed1": ["adapt2"], "card_recommendation_stands": False}


def test_three_percent_needs_a_margin_and_rounds():
    # 2.9% higher in every round: inside the margin.
    result = grader.grade(grader.load(rows(flat({"fixed1": 100.0, "adapt2": 102.9}), lambda a, k, n: 0.7)))
    assert result["beats_fixed1"]["adapt2/prose"]["beats"] is False
    # 5% higher median but only in two of four rounds.
    tps = lambda a, k, n: (100.0 if a != "adapt3" else (120.0 if n < 2 else 99.0))
    result = grader.grade(grader.load(rows(tps, lambda a, k, n: 0.7)))
    entry = result["beats_fixed1"]["adapt3/prose"]
    assert entry["median_vs_fixed1"] > 1.03 and entry["rounds_higher"] == 2 and entry["beats"] is False
    assert result["verdict"]["card_recommendation_stands"] is True


def test_code_win_alone_does_not_change_the_prose_verdict():
    tps = lambda a, k, n: 120.0 if (a, k) == ("adapt2", "code") else 100.0
    result = grader.grade(grader.load(rows(tps, lambda a, k, n: 0.7)))
    assert result["beats_fixed1"]["adapt2/code"]["beats"] is True
    assert result["verdict"]["prose_arms_beating_fixed1"] == []


def test_instability_reading():
    # Adaptive acceptance swings, fixed1's is constant, decode ratios swing only for adaptive.
    tps = lambda a, k, n: 100.0 + (10.0 * (n % 2) if a == "adapt3" else 0.0)
    accept = lambda a, k, n: 0.7 - (0.1 * (n % 2) if a == "adapt3" else 0.0)
    result = grader.grade(grader.load(rows(tps, accept)))
    assert result["instability"]["adapt3/prose"]["reading"] == "controller"
    assert result["instability"]["adapt2/prose"]["reading"] == "neither"  # nothing swings
    # Fixed1's ratio swings as much as the adaptive arm's: the machine, whatever acceptance did.
    tps2 = lambda a, k, n: 100.0 + 10.0 * (n % 2) if a in ("adapt3", "fixed1") else 100.0
    result = grader.grade(grader.load(rows(tps2, accept)))
    assert result["instability"]["adapt3/prose"]["reading"] == "machine"


def test_duplicate_rows_are_an_error():
    data = rows(flat({}), lambda a, k, n: 0.7)
    with pytest.raises(ValueError):
        grader.load(data + data[:1])
