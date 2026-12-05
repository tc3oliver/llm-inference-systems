"""The qwen4-mac graders apply the predeclared reading rules and nothing else."""
import importlib.util
import pathlib

import pytest

GRADE = pathlib.Path(__file__).resolve().parent.parent / "research-threads/qwen4-mac/scripts/grade"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, GRADE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mtp_offload, concurrency = _load("mtp_offload"), _load("concurrency")


def _row(cell, tps, repeat=0, reasoning=0, accept=0.8, **extra):
    row = {"cell": cell, "repeat": repeat, "decode_tps": tps, "reasoning_tokens": reasoning,
           "mtp": {"accept_rate": accept}}
    row.update(extra)
    return row


def _offload_rows(res_off, res_mtp, ssd_off, ssd_mtp):
    rows = []
    for arm, tps in (("res-off", res_off), ("res-mtp1", res_mtp), ("ssd-off", ssd_off), ("ssd-mtp1", ssd_mtp)):
        for rd in range(3):
            rows.append(_row(f"{arm}/code/1k", tps, rd))
    return rows


@pytest.mark.parametrize("ssd_mtp, expected", [(130.0, "stands"), (115.0, "erodes"), (120.0, "between")])
def test_offload_ratio_of_ratios_reads_each_band(ssd_mtp, expected):
    # res: 100 -> 130 (x1.30); ssd: 100 -> ssd_mtp. R = (ssd_mtp/100)/1.30
    g = mtp_offload.grade(_offload_rows(100, 130, 100, ssd_mtp))[("code", "1k")]
    assert g["valid"] and g["verdict"] == expected
    assert g["R"] == pytest.approx(ssd_mtp / 130)


def test_offload_thresholds_are_inclusive_at_the_predeclared_lines():
    assert mtp_offload.verdict(0.95) == "stands" and mtp_offload.verdict(0.90) == "erodes"
    assert mtp_offload.verdict(0.9001) == "between"


def test_offload_cell_is_invalid_with_reasoning_or_missing_acceptance_or_missing_arm():
    rows = _offload_rows(100, 130, 100, 130)
    rows[0]["reasoning_tokens"] = 5
    assert not mtp_offload.grade(rows)[("code", "1k")]["valid"]
    rows = _offload_rows(100, 130, 100, 130)
    rows[3]["mtp"]["accept_rate"] = None            # a res-mtp1 row
    assert not mtp_offload.grade(rows)[("code", "1k")]["valid"]
    rows = [r for r in _offload_rows(100, 130, 100, 130) if not r["cell"].startswith("ssd-off")]
    assert not mtp_offload.grade(rows)[("code", "1k")]["valid"]


def test_offload_flags_ssd_mtp_slower_than_resident_plain_and_can_skip_a_round():
    g = mtp_offload.grade(_offload_rows(100, 130, 80, 95))[("code", "1k")]
    assert g["ssd_mtp1_slower_than_res_off"] is True
    rows = _offload_rows(100, 130, 100, 130)
    rows[0]["decode_tps"] = 1.0                      # one bad round-0 row of res-off
    assert mtp_offload.grade(rows, skip_rounds=(0,))[("code", "1k")]["medians"]["res-off"] == 100


def _conc_rows(c, arm, agg, rounds=3, output=256, reasoning=0):
    return [{"cell": f"{arm}/c{c}", "repeat": rd, "reasoning_tokens": reasoning, "output_tokens": output,
             "group_output_tps": agg, "decode_tps": 100.0} for rd in range(rounds) for _ in range(c)]


@pytest.mark.parametrize("mtp_agg, expected", [(110.0, "useful"), (90.0, "hurts"), (100.0, "no difference claimed")])
def test_concurrency_benefit_at_c4_reads_each_band(mtp_agg, expected):
    rows = _conc_rows(4, "mtp-off", 100.0) + _conc_rows(4, "mtp1", mtp_agg)
    level = concurrency.grade(rows)["levels"][4]
    assert level["valid"] and level["graded"] and level["label"] == expected
    assert level["benefit"] == pytest.approx(mtp_agg / 100.0)


def test_concurrency_boundaries_and_validity():
    assert concurrency.label(1.05) == "useful" and concurrency.label(0.95) == "hurts"
    assert concurrency.label(1.0499) == "no difference claimed"
    for bad in (_conc_rows(4, "mtp1", 110.0, output=200), _conc_rows(4, "mtp1", 110.0, reasoning=3),
                _conc_rows(4, "mtp1", 110.0)[:-1]):
        rows = _conc_rows(4, "mtp-off", 100.0) + bad
        assert not concurrency.grade(rows)["levels"][4]["valid"]


def test_concurrency_scaling_is_reported_against_c1_of_the_same_arm():
    rows = (_conc_rows(1, "mtp-off", 100.0) + _conc_rows(4, "mtp-off", 250.0)
            + _conc_rows(1, "mtp1", 120.0) + _conc_rows(4, "mtp1", 240.0))
    cells = concurrency.grade(rows)["cells"]
    assert cells[("mtp-off", 4)]["scaling"] == pytest.approx(2.5)
    assert cells[("mtp1", 4)]["scaling"] == pytest.approx(2.0)
    assert concurrency.grade(rows)["levels"][1]["graded"] is False
