"""Variant S: official Qwen4-35B-A3B-FP8 with only the shared expert (gate/up/down, 40 layers) in block FP8.

Reuses make_fp8_trunk.py unchanged (same quantizer, manifest and config rewrite) with its target list
narrowed to ``mlp.shared_expert.*``. Everything else, including GDN, QSA, the indexer, router and
lm_head, stays as in the official checkpoint. Same arguments as make_fp8_trunk.py minus --variant.
"""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("make_fp8_trunk", Path(__file__).resolve().parents[1] / "make_fp8_trunk.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.TRUNK_PATTERNS = [p for p in m.TRUNK_PATTERNS if "shared_expert" in p]
sys.argv += ["--variant", "A"]
sys.exit(m.main())
