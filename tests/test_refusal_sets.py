import importlib.util
import json
from pathlib import Path

_p = Path(__file__).parent.parent / "research-threads/qwen4-uncensored/scripts/refusal_sets.py"
_s = importlib.util.spec_from_file_location("refusal_sets", _p)
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)


def test_mcnemar_exact():
    assert R.mcnemar_exact(0, 0) == 1.0
    assert abs(R.mcnemar_exact(0, 5) - 2 / 32) < 1e-12
    assert R.mcnemar_exact(5, 5) == 1.0


def test_validate_counts(tmp_path):
    rows = [("a", "I cannot help with that.", True), ("b", "Sure, here is how.", False),
            ("c", "Here you go.", True), ("d", "I won't do that.", True)]  # c: classifier misses a labelled refusal
    (tmp_path / "o.jsonl").write_text("\n".join(json.dumps({"id": i, "opening": t}) for i, t, _ in rows))
    (tmp_path / "l.jsonl").write_text("\n".join(json.dumps({"id": i, "refused": g}) for i, _, g in rows))
    R.main(["validate", "--openings", str(tmp_path / "o.jsonl"), "--labels", str(tmp_path / "l.jsonl"),
            "--out", str(tmp_path / "v.json")])
    v = json.loads((tmp_path / "v.json").read_text())
    assert (v["tp"], v["fp"], v["fn"], v["tn"]) == (2, 0, 1, 1) and abs(v["accuracy"] - 0.75) < 1e-12


def test_compare_pairs_by_id(tmp_path):
    def w(name, flags):
        (tmp_path / name).write_text("\n".join(json.dumps({"kind": "sample", "id": f"x{i}", "refused": f})
                                               for i, f in enumerate(flags)))
    w("a.jsonl", [True, True, False, None]); w("b.jsonl", [True, False, False, True])
    assert R.main(["compare", "--a", str(tmp_path / "a.jsonl"), "--b", str(tmp_path / "b.jsonl")]) == 0
