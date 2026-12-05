import json

import pytest

from tools.optkit.bit_alloc import allocate, frontier, kl_all, main, make_options

GB = 1_000_000_000


def opt(comp, name, saved, kl):
    return {"component": comp, "option": name, "bytes_delta": -saved, "kl_delta": kl, "kl_file": "x"}


OPTS = [opt("ple", "p3", 2 * GB, 0.004), opt("ple", "p2", 5 * GB, 0.014),
        opt("gdn", "g5", 0.4 * GB, 0.002), opt("gdn", "g4", 0.5 * GB, 0.006),
        opt("head", "h4", 0.1 * GB, 0.001)]


def test_one_option_per_component_and_least_kl():
    _, kl, ch = allocate(OPTS, 2.3 * GB)
    assert [o["option"] for o in ch] == ["g5", "p3"] and kl == pytest.approx(0.006)
    comps = [o["component"] for o in ch]
    assert len(set(comps)) == len(comps)


def test_picks_the_bigger_option_when_needed_and_unreachable_is_none():
    _, kl, ch = allocate(OPTS, 5.4 * GB)
    assert {o["option"] for o in ch} == {"p2", "g5"} and kl == pytest.approx(0.016)
    assert allocate(OPTS, 7 * GB) is None


def test_frontier_is_pareto_and_savings_are_exact_bytes():
    pts = frontier(OPTS)
    assert all(a[1] < b[1] for a, b in zip(pts, pts[1:])) and pts[0][0] == 0
    s, _, ch = pts[-1]
    assert s == sum(-o["bytes_delta"] for o in ch)


def test_option_that_grows_bytes_is_used_when_it_buys_kl():
    # re-quantizing a table up costs a GB and gains 0.002 KL, so ple2 + up beats ple2 alone at the same target
    s, kl, ch = allocate(OPTS + [opt("hc", "up", -GB, -0.002)], 3.5 * GB)
    assert {o["option"] for o in ch} == {"p2", "up"} and s == 4 * GB and kl == pytest.approx(0.012)


def test_make_options_and_cli(tmp_path, capsys):
    for name, v in (("base", 0.03), ("a", 0.04)):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps({"category": "all", "kl_mean": v}) + "\n")
    spec = {"base_kl_file": "base.jsonl", "rows": [
        {"component": "ple", "option": "p3", "kl_file": "a.jsonl", "bytes_delta": -2 * GB, "bytes_basis": "derived"}]}
    rows = make_options(spec, tmp_path)
    assert rows[0]["kl_delta"] == pytest.approx(0.01) and rows[0]["bytes_basis"] == "derived"
    (tmp_path / "o.jsonl").write_text(json.dumps(rows[0]) + "\n")
    (tmp_path / "ad.json").write_text(json.dumps({"total_bytes": 10 * GB, "components": {"ple": {}}}))
    main(["allocate", "--adapter", str(tmp_path / "ad.json"), "--options", str(tmp_path / "o.jsonl"), "--save-bytes", str(GB)])
    out = json.loads(capsys.readouterr().out)
    assert out["predicted_total_bytes"] == 8 * GB and "PREDICTION" in out["status"]
    assert kl_all(tmp_path / "a.jsonl") == 0.04
    with pytest.raises(SystemExit):
        (tmp_path / "o2.jsonl").write_text(json.dumps({**rows[0], "component": "nope"}) + "\n")
        main(["allocate", "--adapter", str(tmp_path / "ad.json"), "--options", str(tmp_path / "o2.jsonl"), "--save-bytes", "1"])
