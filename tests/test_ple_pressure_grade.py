"""research-threads/qwen4-mac/scripts/grade/ple_pressure.py on synthetic rows and vmstat samples."""
import importlib.util
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "research-threads/qwen4-mac/scripts/grade/ple_pressure.py"
spec = importlib.util.spec_from_file_location("ple_pressure_under_test", P)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

T0 = 1_800_000_000  # 2027-01-15T08:00:00Z
PAGE = 16384


def samples(gb_per_s, start=T0 - 5, end=T0 + 200):
    per = int(gb_per_s * 1e9 / PAGE)
    return [{"t": float(t), "page_size": PAGE, "pageins": 1000 + per * (t - start)} for t in range(start, end)]


def row(tps, offset=0, cell="ssd/32k/cold"):
    return {"cell": cell, "decode_tps": tps, "ttft_s": 5.0, "e2e_s": 15.0,
            "timestamp": g.time.strftime("%Y-%m-%dT%H:%M:%SZ", g.time.gmtime(T0 + offset))}


def run(free_tps, press_tps, gb_per_s):
    rows = {("m", "free"): [row(free_tps), row(free_tps, 30)], ("m", "pressure"): [row(press_tps, 60), row(press_tps, 90)]}
    return g.grade(rows, samples(gb_per_s))[0]


@pytest.mark.parametrize("ratio,verdict", [
    (0.9, "offload stays cheap under pressure"), (0.85, "offload stays cheap under pressure"),
    (0.5, "oMLX factor stands"), (0.3, "oMLX factor stands"), (0.7, "between: report both numbers")])
def test_ratio_thresholds_are_inclusive(ratio, verdict):
    r = run(100.0, 100.0 * ratio, 1.0)
    assert r["verdict"] == verdict and r["ratio"] == pytest.approx(ratio)


def test_pressure_without_pageins_is_invalid_whatever_the_ratio():
    r = run(100.0, 40.0, 0.01)  # 0.01 GB/s over a ~9 s window: far below 1 GB
    assert r["verdict"].startswith("invalid") and r["n_pressure_valid"] == 0 and "ratio" not in r


def test_only_requests_over_one_gb_enter_the_ratio():
    rows = {("m", "free"): [row(100.0)], ("m", "pressure"): [row(50.0, 60), row(100.0, 90)]}
    s = samples(0.0)
    for x in s:  # page-ins only during the first pressure request's decode
        if x["t"] > T0 + 60 + 6:
            x["pageins"] += int(5e9 / PAGE)
    r = g.grade(rows, s)[0]
    assert r["n_pressure_valid"] == 1 and r["pressure_decode_tps"] == 50.0


def test_under_one_gb_does_not_pass():
    narrow, _ = g.request_pageins(row(1.0), samples(0.1))  # 0.1 GB/s over the inner window of 9 s is 0.9 GB
    assert narrow < g.MIN_PAGEIN_GB
    assert g.pagein_gb([{"t": 0.0, "page_size": 1000, "pageins": 0}, {"t": 1.0, "page_size": 1000, "pageins": 10**6}],
                       0, 1, True) == pytest.approx(1.0)


def test_missing_free_arm_is_invalid():
    rows = {("m", "pressure"): [row(50.0)]}
    assert g.grade(rows, samples(1.0))[0]["verdict"] == "invalid: missing arm"


def test_null_decode_tps_is_left_out_not_counted_as_zero():
    rows = {("m", "free"): [row(100.0), row(None, 30)], ("m", "pressure"): [row(90.0, 60), row(None, 90)]}
    r = g.grade(rows, samples(1.0))[0]
    assert r["n_free"] == 1 and r["n_pressure"] == 1 and r["ratio"] == pytest.approx(0.9)


def test_window_with_under_two_samples_is_unmeasured_not_zero():
    one = [{"t": 5.0, "page_size": 1000, "pageins": 7}]
    assert g.pagein_gb(one, 0, 10, True) is None
    rows = {("m", "free"): [row(100.0)], ("m", "pressure"): [row(50.0, 60)]}
    r = g.grade(rows, [])[0]
    assert r["pagein_gb"] == [None] and r["n_pressure_valid"] == 0
