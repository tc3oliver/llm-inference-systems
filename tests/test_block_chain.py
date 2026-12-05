"""Reading rule and validity checks of tools/qwen4_profile/block_chain.py, on synthetic rows."""

import pytest

from tools.qwen4_profile import block_chain as bc


def row(label, layer, arm, us, bits=4, build=10.0, spread=0.01, engaged=True, folded=True, fold=True):
    chains = [us * (1 - spread / 2), us, us * (1 + spread / 2)]
    return {"label": label, "layer": layer, "arm": arm, "median_us": us, "chain_us": chains,
            "build_us": build, "down_bits": bits, "engaged": engaged, "shared_folded": folded,
            "expect_fold": fold}


def model(label, layers, fused, extra=None, chain_only=20.0):
    """Rows for `layers` = {layer: down bits}; `fused` us per call, `extra` arm -> added us."""
    extra = extra or {}
    rows = []
    for layer, bits in layers.items():
        rows.append(row(label, layer, "chain-only", chain_only, bits))
        rows.append(row(label, layer, "fused", chain_only + fused + (1.0 if bits == 5 else 0.0), bits))
        for arm, add in extra.items():
            rows.append(row(label, layer, arm, chain_only + fused + (1.0 if bits == 5 else 0.0) + add, bits))
    return rows


LAYERS = {5: 4, 8: 4, 4: 5, 20: 5}


def test_terms_subtract_the_chain_only_arm():
    rows = model("h", LAYERS, 100.0, {"no-shared-fold": 1.0, "composed": 24.0})
    t = bc.terms(rows, "h")
    assert t["fused"] == pytest.approx(100.5)
    assert t["shared_fold"] == pytest.approx(1.0)
    assert t["fusion"] == pytest.approx(23.0)
    assert t["down5_minus_down4"] == pytest.approx(1.0)


def test_method_valid_when_it_reproduces_the_served_fusion_and_fold_gains():
    # 23 us per layer over 40 layers is 0.92 ms; 1.25 us is 0.05 ms.
    rows = model("h", LAYERS, 100.0, {"no-shared-fold": 1.25, "composed": 24.25})
    r = bc.report(rows, "h")
    assert r["method_valid"] and not r["validity_problems"]
    assert r["method_checks"]["fusion_gain_ms"] == pytest.approx(0.92)


def test_method_invalid_when_the_chain_does_not_see_the_known_fusion_gain():
    rows = model("h", LAYERS, 100.0, {"no-shared-fold": 1.25, "composed": 2.0})
    assert not bc.report(rows, "h")["method_valid"]


def test_host_bound_and_unstable_chains_are_flagged():
    rows = model("h", LAYERS, 100.0, {"no-shared-fold": 1.25, "composed": 24.25})
    rows[1]["build_us"] = 0.9 * rows[1]["median_us"]
    rows[3]["chain_us"] = [100.0, 120.0, 140.0]
    problems = bc.validity(rows)
    assert any("build" in p for p in problems) and any("spread" in p for p in problems)
    assert not bc.report(rows, "h")["method_valid"]


def test_unengaged_plan_or_missing_fold_is_flagged():
    rows = model("h", LAYERS, 100.0, {"no-shared-fold": 1.25, "composed": 24.25})
    rows[1]["engaged"] = False
    rows[5]["shared_folded"] = False
    problems = bc.validity(rows)
    assert any("not engaged" in p for p in problems) and any("not folded" in p for p in problems)


@pytest.mark.parametrize("delta,verdict", [(1.6, "a term"), (1.0, "partial"), (0.3, "not a term")])
def test_down_bits_thresholds(delta, verdict):
    rows = model("h", LAYERS, 100.0, {"no-shared-fold": 1.25, "composed": 24.25})
    for r in rows:
        if r["arm"] == "fused" and r["down_bits"] == 5:
            r["median_us"] = 120.0 + delta
            r["chain_us"] = [120.0 + delta] * 3
        if r["arm"] == "fused" and r["down_bits"] == 4:
            r["median_us"] = 120.0
            r["chain_us"] = [120.0] * 3
    assert bc.report(rows, "h")["down_bits_verdict"] == verdict


@pytest.mark.parametrize("gap,verdict", [(10.0, "gap is in the block"), (4.0, "partial"), (1.0, "gap is not in the block")])
def test_isolated_gap_against_the_affine_block(gap, verdict):
    rows = model("h", LAYERS, 100.0 + gap, {"no-shared-fold": 1.25, "composed": 24.25}) + model("e", LAYERS, 100.0)
    r = bc.report(rows, "h", "e")
    assert r["gap_verdict"] == verdict
    assert r["isolated_gap_us"] == pytest.approx(gap)


def test_accounted_share_counts_only_positive_terms():
    rows = model("h", LAYERS, 110.0, {"no-shared-fold": 1.25, "composed": 24.25,
                                      "no-rotation": -4.0, "swiglu-for-act-split": -3.0}) + model("e", LAYERS, 100.0)
    r = bc.report(rows, "h", "e")
    # rotation 4 + act 3 + down bits 1.0 * 29 / 40
    assert r["accounted_us"] == pytest.approx(7.725)
    assert r["accounted_share"] == pytest.approx(0.7725)
    assert r["accounted_enough"] is False


@pytest.mark.parametrize("extra", [{"no-shared-fold": 1.25}, {"composed": 24.25}])
def test_a_run_with_only_one_served_check_is_invalid(extra):
    rows = model("h", LAYERS, 100.0, extra)
    assert not bc.report(rows, "h")["method_valid"]


def test_missing_four_or_five_bit_layers_is_invalid():
    only4 = model("h", {5: 4, 8: 4}, 100.0, {"no-shared-fold": 1.25, "composed": 24.25})
    r = bc.report(only4, "h")
    assert not r["method_valid"] and any("4-bit and 5-bit" in p for p in r["validity_problems"])
    nobits = model("h", {5: None, 4: None}, 100.0, {"no-shared-fold": 1.25, "composed": 24.25})
    assert not bc.report(nobits, "h")["method_valid"]


def test_gap_of_exactly_three_us_is_not_in_the_block():
    rows = model("h", LAYERS, 103.0, {"no-shared-fold": 1.25, "composed": 24.25}) + model("e", LAYERS, 100.0)
    assert bc.report(rows, "h", "e")["gap_verdict"] == "gap is not in the block"
