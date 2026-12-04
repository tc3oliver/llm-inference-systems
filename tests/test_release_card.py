"""Release card generator and upload gate. No network."""

import importlib.util
import json
import sys
import types
from pathlib import Path

REL = Path(__file__).resolve().parent.parent / "research-threads/qwen4-mac/release"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mc, up = _load("make_card"), _load("upload")


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return str(path)


def _inputs(tmp_path, complete=True):
    models = ["mine", "other", "bf16"] if complete else ["mine"]
    ev = [{"kind": "summary", "task": t, "model": m, "score": 0.5, "ci_low": 0.4, "ci_high": 0.6, "n": 50}
          for m in models for t in ("gsm8k", "tools")]
    kl = [{"model": m, "category": "all", "kl_mean": 0.01, "kl_p99": 0.2, "top1_agreement": 0.95,
           "ppl_ref": 5.0, "ppl_cand": 5.1} for m in models if m != "bf16"]
    perf = [{"model_id": "mine", "prompt_tokens": 1024, "ttft_s": 1.0 + i, "decode_tps": 50.0,
             "model_settings": {"qwen4_ple_ssd_offload": False}, "peak_mem_gb": 20.0} for i in range(3)]
    perf.append({"model_id": "mine", "prompt_tokens": 1024, "ttft_s": 0.01, "decode_tps": 50.0, "cached_tokens": 1000,
                 "cell": "x/warm", "model_settings": {"qwen4_ple_ssd_offload": False}, "peak_rss_gb": 99.0})
    (tmp_path / "w.bin").write_bytes(b"x" * 1000)
    return ["--name", "mine", "--compare-name", "other", "--ref-name", "bf16", "--variant", "oQ4h-mtp",
            "--hadamard", "--model-dir", str(tmp_path),
            "--evals", _write(tmp_path / "e.jsonl", ev), "--kl", _write(tmp_path / "k.jsonl", kl),
            "--perf", _write(tmp_path / "p.jsonl", perf), "--out", str(tmp_path / "README.md")]


def test_complete_card_has_numbers_and_passes_gate(tmp_path):
    mc.main(_inputs(tmp_path))
    text = (tmp_path / "README.md").read_text()
    assert "0.01000" in text and "0.500 [0.400, 0.600] n=50" in text
    assert "TTFT" in text and "20.0 GB" in text and "| 2.00 |" in text  # median ttft of 1,2,3
    assert "oQh codes are oMLX-only" in text and "46a31ded" in text
    assert up.check(tmp_path) == []


def test_missing_measurements_say_not_measured_and_block_upload(tmp_path):
    mc.main(_inputs(tmp_path, complete=False))
    text = (tmp_path / "README.md").read_text()
    assert "not measured" in text
    assert "Quality section contains 'not measured'" in up.check(tmp_path)
    assert up.main([str(tmp_path), "--repo", "u/n", "--publish"]) == 1


def test_no_perf_renders_not_measured(tmp_path):
    args = _inputs(tmp_path)
    args[args.index("--perf") + 1] = _write(tmp_path / "empty.jsonl", [])
    mc.main(args)
    assert "Measured resident memory" not in (tmp_path / "README.md").read_text()


def test_upload_requires_publish_and_never_calls_hub_without_it(tmp_path, monkeypatch):
    mc.main(_inputs(tmp_path))
    calls = []

    class Api:
        def create_repo(self, *a, **k):
            calls.append(("create", k))

        def upload_folder(self, **k):
            calls.append(("upload", k))

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api))
    assert up.main([str(tmp_path), "--repo", "u/n"]) == 0 and calls == []
    assert up.main([str(tmp_path), "--repo", "u/n", "--publish"]) == 0
    assert calls[0][1]["private"] is False and calls[1][0] == "upload"


def test_env_file_blocks_upload(tmp_path):
    mc.main(_inputs(tmp_path))
    (tmp_path / ".env").write_text("x")
    assert any(".env" in p for p in up.check(tmp_path))


def test_reference_without_task_scores_does_not_block(tmp_path):
    args = _inputs(tmp_path)
    ev = [{"kind": "summary", "task": t, "model": m, "score": 0.5, "ci_low": 0.4, "ci_high": 0.6, "n": 50}
          for m in ("mine", "other") for t in ("gsm8k", "tools")]
    args[args.index("--evals") + 1] = _write(tmp_path / "e2.jsonl", ev)
    mc.main(args)
    assert "not run: BF16 does not fit" in (tmp_path / "README.md").read_text()
    assert up.check(tmp_path) == []
