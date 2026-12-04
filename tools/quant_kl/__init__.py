"""Streaming BF16-reference KL scorer for quantized checkpoints.

``kl`` is pure numpy; ``corpus`` builds deterministic text; ``cli`` needs mlx and
an oMLX checkout (set OMLX_SRC if ``omlx`` is not importable).
"""
