import json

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
