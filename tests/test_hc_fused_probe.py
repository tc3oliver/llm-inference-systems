"""The hc_fused dispatch probe counts dispatches and leaves results alone."""
import importlib.util
import pathlib
import sys
import types

import pytest

PROBE = (pathlib.Path(__file__).resolve().parent.parent
         / "research-threads/qwen4-mac/scripts/hc-fused-probe/sitecustomize.py")


@pytest.fixture
def probe():
    before = list(sys.meta_path)
    spec = importlib.util.spec_from_file_location("hc_probe_under_test", PROBE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.meta_path[:] = before          # the probe installs a finder at import


def _fakes(fused_result):
    hc_fused = types.ModuleType("hc_fused")
    hc_fused.fused_forward = lambda m, x, write=None: fused_result
    hc_fused.prefill_forward = lambda m, x, write=None: None
    hc_fused.dense_forward = lambda m, x, write=None, target_verify=False: None
    language = types.ModuleType("language")

    class Qwen4ExpGatedResidual:
        def __call__(self, x, write=None):
            fused = hc_fused.fused_forward(self, x)
            if fused is not None:
                return fused
            if write is not None:                    # the write path recurses
                return self(x)
            return self._forward(x)

        def _forward(self, x):
            return ("eager", x)

    language.Qwen4ExpGatedResidual = Qwen4ExpGatedResidual
    return hc_fused, language


def test_counts_a_served_call_and_a_fallback_and_keeps_results(probe):
    hc_fused, language = _fakes(("fused", 1))
    probe.instrument_hc_fused(hc_fused)
    probe.instrument_language(language)
    layer = language.Qwen4ExpGatedResidual()
    assert layer(1) == ("fused", 1)                  # result unchanged
    assert probe.counts["calls"] == 1 and probe.counts["fused"] == 1
    assert probe.counts["fallback"] == 0

    hc_fused2, language2 = _fakes(None)
    probe.instrument_hc_fused(hc_fused2)
    probe.instrument_language(language2)
    assert language2.Qwen4ExpGatedResidual()(2) == ("eager", 2)
    assert probe.counts["calls"] == 2 and probe.counts["fallback"] == 1
    assert probe.counts["eager_forward"] == 1


def test_recursion_through_the_write_path_counts_one_outer_call(probe):
    hc_fused, language = _fakes(None)
    probe.instrument_hc_fused(hc_fused)
    probe.instrument_language(language)
    language.Qwen4ExpGatedResidual()(3, write=object())
    assert probe.counts["calls"] == 1


def test_logs_one_line_every_n_calls(probe, capsys, monkeypatch):
    monkeypatch.setattr(probe, "_LOG_EVERY", 3)
    hc_fused, language = _fakes(("fused", 0))
    probe.instrument_hc_fused(hc_fused)
    probe.instrument_language(language)
    layer = language.Qwen4ExpGatedResidual()
    for _ in range(7):
        layer(0)
    lines = [l for l in capsys.readouterr().err.splitlines() if l.startswith("probe: hc_fused")]
    assert len(lines) == 2 and "calls=3" in lines[0] and "calls=6" in lines[1]


def test_finder_ignores_unrelated_modules(probe):
    assert probe._Hook().find_spec("json.decoder", None) is None
    assert probe._Hook().find_spec("pkg.qwen4_exp.other", None) is None
