import importlib.util
import json
from pathlib import Path

import pytest

P = Path(__file__).parent.parent / "research-threads/qwen4-compression/release/make_notes.py"
spec = importlib.util.spec_from_file_location("make_notes", P)
mn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mn)


def _toolslong(path, model, n):
    rows = [{"kind": "sample", "model": model, "case": i // 4, "turn": i % 4, "score": 1.0, "prompt_tokens": 9} for i in range(n)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_duplicate_toolslong_rows_for_one_model_are_rejected(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _toolslong(a, "m", 8)
    _toolslong(b, "m", 8)
    rows = mn.rows([a])
    assert mn.sum_toolslong(rows)["m"][1] == 8
    with pytest.raises(SystemExit) as e:
        mn.sum_toolslong(rows + mn.rows([b]))
    assert "duplicate tools_long row" in str(e.value)
