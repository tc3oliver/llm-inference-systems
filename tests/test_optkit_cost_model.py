import pytest

from tools.optkit.cost_model import backtest, fit, predict, rank_inversions

TRUE = {"c": {"1k": 0.9, "8k": 1.1}, "p": 0.02, "q": 0.5}
FEATS = {n: {"name": n, "read_gb": r, "unfused_gdn_layers": u, "oqh_experts": f}
         for n, r, u, f in [("a", 3.0, 0, 1), ("b", 2.2, 20, 1), ("c", 3.0, 0, 0), ("d", 2.6, 0, 1), ("e", 2.4, 10, 0)]}


def _T(f, ctx):
    return TRUE["c"][ctx] + f["read_gb"] + TRUE["p"] * f["unfused_gdn_layers"] + TRUE["q"] * f["oqh_experts"]


def _rows():
    rows = []
    for s, ref, arms in [("s1", "a", ["b", "c"]), ("s2", "a", ["d", "e"]), ("s3", "d", ["b", "c"]), ("s4", "c", ["e", "b"])]:
        for ctx in ("1k", "8k"):
            for arm in arms:
                rows.append({"session": s, "ctx": ctx, "ref": ref, "arm": arm,
                             "ratio": _T(FEATS[ref], ctx) / _T(FEATS[arm], ctx)})  # ratio = tps_arm / tps_ref
    return rows


def test_equation_direction_and_recovery():
    rows = _rows()
    par = fit(rows, FEATS)
    assert par["p"] == pytest.approx(TRUE["p"], abs=1e-6) and par["q"] == pytest.approx(TRUE["q"], abs=1e-6)
    assert predict(rows[0], FEATS, par) == pytest.approx(rows[0]["ratio"], rel=1e-9)
    # a build that reads fewer bytes is faster: the ratio is above 1
    assert predict({"ctx": "1k", "ref": "a", "arm": "d"}, FEATS, par) > 1.0


def test_backtest_and_rank_inversions():
    bt = backtest(_rows(), FEATS)
    assert all(abs(r["rel_err"]) < 1e-6 for r in bt if r.get("pred_ratio"))
    bad, n = rank_inversions(bt)
    assert bad == [] and n > 0
    swapped = [dict(r, pred_ratio=1.0 / r["pred_ratio"]) if r["arm"] == "b" else r for r in bt]
    assert rank_inversions(swapped)[0]


def test_unidentified_term_is_visible_in_leave_one_out():
    # "c" is the only non-oqh build and only s1 contains it: holding s1 out leaves every training build oqh, so q is unidentified
    rows = [r for r in _rows() if (r["session"] == "s1" and r["arm"] == "c") or (r["session"] == "s3" and r["arm"] == "b")
            or (r["session"] == "s2" and r["arm"] == "d")]
    bt = backtest(rows, FEATS)
    held = [r for r in bt if r["session"] == "s1"]
    assert held and abs(held[0]["rel_err"]) > 0.05
