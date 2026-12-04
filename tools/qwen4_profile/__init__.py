"""Per-component decode/prefill profiler for Qwen4 (oMLX-vendored qwen4_exp model).

``aggregate`` is pure Python (component classification, inclusive/exclusive
accounting, JSON shape). ``profiler`` and ``tiny`` need mlx and an oMLX checkout
(set OMLX_SRC if ``omlx`` is not importable). See README.md for the method and
for what the synchronized timings do and do not mean.
"""
