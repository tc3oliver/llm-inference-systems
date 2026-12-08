import json
import pathlib

import pytest

from harness import schema
from tools.optkit import compare as C


def test_rotation_rotates_each_round():
    arms = ["a", "b"]
    assert [C.rotation(arms, r) for r in range(3)] == [["a", "b"], ["b", "a"], ["a", "b"]]
    assert C.rotation(["a", "b", "c"], 4) == ["b", "c", "a"]


def test_round_config_numbers_repeat_by_round():
    cell = C.round_config("m", 2, 1024, 64)["cells"][0]
    assert cell["repeat_offset"] == 2 and cell["repeats"] == 1 and cell["cache_clear"]


def test_record_with_nothing_measured_is_valid_and_null(tmp_path):
    rec = C.assemble_record("m", tmp_path / "m", [], None, None, None, [])
    schema.validate_run(rec)
    assert rec["decode_tps"] is None and rec["peak_rss_gb"] is None
    assert rec["correctness"]["top1_agree"] is None
    assert json.loads(rec["notes"])["stored_bytes"] is None


def test_record_assembly_medians(tmp_path):
    runs = [{"prompt_tokens": 1000, "prefill_s": 2.0, "ttft_s": 2.1, "decode_tps": d, "peak_rss_gb": g,
             "output_tokens": 128, "decode_s": 1.0} for d, g in ((10, 5), (30, 7), (20, 6))]
    rec = C.assemble_record("m", tmp_path / "m", runs, 123, {"top1_agreement": 0.9, "kl_mean": 0.01},
                            {"gsm8k": 0.5}, [["m"]])
    assert rec["decode_tps"] == 20 and rec["peak_rss_gb"] == 7
    assert rec["server_timing"]["prompt_tps"] == 500
    assert rec["correctness"]["top1_agree"] == 0.9
    notes = json.loads(rec["notes"])
    assert notes["stored_bytes"] == 123 and notes["eval"] == {"gsm8k": 0.5} and notes["kl_mean_vs_bf16"] == 0.01


def test_stored_bytes(tmp_path):
    assert C.stored_bytes(tmp_path) is None
    (tmp_path / "a.safetensors").write_bytes(b"xx")
    (tmp_path / "b.safetensors").write_bytes(b"yyy")
    assert C.stored_bytes(tmp_path) == 5


def test_compare_refuses_production_port(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    monkeypatch.setenv("OMLX_PORT", "8000")
    with pytest.raises(SystemExit):
        C.compare({"a": tmp_path / "a", "b": tmp_path / "b"}, tmp_path / "o", 1, 1024, 8, None, None, 1,
                  run=lambda *a, **k: None)


def test_round_config_grid_cells_and_settings():
    c = C.round_config("m", 1, [1024, 8192], 256, [0, 1], {"trust_remote_code": True})
    assert c["reload_on_change"] is True
    assert [x["name"] for x in c["cells"]] == ["mtp0/1024", "mtp0/8192", "mtp1/1024", "mtp1/8192"]
    off, on = c["cells"][0]["settings"], c["cells"][2]["settings"]
    assert off == {"trust_remote_code": True, "mtp_enabled": False, "mtp_fixed_depth": None,
                   "mtp_adaptive_max_depth": None}
    assert on["mtp_enabled"] is True and on["mtp_fixed_depth"] == 1
    assert all(x["repeat_offset"] == 1 for x in c["cells"])
    assert C.round_config("m", 0, 1024, 64)["reload_on_change"] is False


def test_compare_writes_one_record_per_arm_and_cell(tmp_path, monkeypatch):
    for d in ("a", "b", "c"):
        (tmp_path / "m" / d).mkdir(parents=True)
    monkeypatch.setenv("OMLX_PORT", "8011")
    out = tmp_path / "o"

    def fake_run(cmd, env=None, check=True):
        if "harness.run" in cmd:
            path = pathlib.Path(cmd[cmd.index("--out") + 1])
            with path.open("a") as fh:
                for cell, tps in (("mtp0/1024", 10.0), ("mtp1/1024", 20.0)):
                    fh.write(json.dumps({"run_id": f"x/{cell}", "cell": cell, "decode_tps": tps}) + "\n")

    recs = C.compare({d: tmp_path / "m" / d for d in ("a", "b", "c")}, out, 1, [1024], 8, None, None, 1,
                     run=fake_run, mtp_depths=[0, 1])
    assert [(r["cell"], r["decode_tps"]) for r in recs] == [
        (f"{d}/{c}", t) for d in "abc" for c, t in (("mtp0/1024", 10.0), ("mtp1/1024", 20.0))]


def test_server_env_reaches_the_server_start_command(tmp_path):
    for n in ("a", "b"): (tmp_path / n).mkdir()
    calls = []
    C.compare({"a": tmp_path / "a", "b": tmp_path / "b"}, tmp_path / "o", 1, 1024, 8, None, None, 1,
              run=lambda cmd, env=None, check=True: calls.append(cmd), server_env=["PYTHONPATH=/x"])
    starts = [c for c in calls if "start" in c]
    assert starts and all(c[-2:] == ["--env", "PYTHONPATH=/x"] for c in starts)
