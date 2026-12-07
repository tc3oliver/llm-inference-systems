import pytest

from harness import run as hrun
from tools.optkit import kv_arms as K
from tools.optkit.compare import rotation


def test_every_round_has_every_arm_and_order_rotates():
    cfg = K.build_config("m", 3)
    per_round = {}
    for c in cfg["cells"]:
        per_round.setdefault(c["repeat_offset"], []).append(c["name"].split("/")[0])
    assert set(per_round) == {0, 1, 2}
    for r, names in per_round.items():
        arms = list(dict.fromkeys(names))
        assert arms == rotation(list(K.ARMS), r)
        assert len(names) == len(K.ARMS) * len(K.LENGTHS)


def test_every_arm_names_every_kv_key_so_nothing_leaks():
    keys = {frozenset(v) for v in K.ARMS.values()}
    assert len(keys) == 1
    assert K.ARMS["off"]["turboquant_kv_enabled"] is False


def test_affine_arms_pass_omlx_validation_rule():
    for name in ("affine8", "affine4", "affine4-all"):
        v = K.ARMS[name]
        assert v["turboquant_kv_bits"] == {"affine8": 8, "affine4": 4, "affine4-all": 4}[name]
        assert v["turboquant_kv_scheme"] == name.split("-")[0]


def test_only_the_agreement_prompt_records_output_and_plan_has_unique_ids():
    cfg = K.build_config("m", 2)
    assert {c["record_output"] for c in cfg["cells"] if c["name"].endswith("/32k")} == {True}
    assert {c["record_output"] for c in cfg["cells"] if c["name"].endswith("/64k")} == {False}
    ids = [e["run_id"] for e in hrun.plan(cfg, __import__("pathlib").Path("/nonexistent/x.jsonl"))]
    assert len(ids) == len(set(ids))


def test_refuses_production_port_and_nonempty_out(tmp_path, monkeypatch):
    monkeypatch.setenv("OMLX_PORT", "8000")
    with pytest.raises(SystemExit):
        K.main(["--model-dir", str(tmp_path / "m"), "--out-dir", str(tmp_path / "o")], run=lambda *a, **k: None)
    monkeypatch.setenv("OMLX_PORT", "8011")
    (tmp_path / "o").mkdir(); (tmp_path / "o" / "x").write_text("1")
    with pytest.raises(SystemExit):
        K.main(["--model-dir", str(tmp_path / "m"), "--out-dir", str(tmp_path / "o")], run=lambda *a, **k: None)


def test_arm_and_length_subsets_for_the_poc():
    cfg = K.build_config("m", 2, arms={k: K.ARMS[k] for k in ("off", "affine4")}, lengths=(32768,))
    order = [c["name"] for c in cfg["cells"]]
    assert order == ["off/32k", "affine4/32k", "affine4/32k", "off/32k"]  # ABBA: matched in time
