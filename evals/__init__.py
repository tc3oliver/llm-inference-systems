"""Quality evals for comparing quantized variants of one model.

Scores only: no prompt or completion text is ever written to disk
(DATA_POLICY.md). Datasets are fetched at run time into a cache outside the
repository and are never committed.
"""
