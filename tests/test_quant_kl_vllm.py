"""Parsing and format conversion for the vLLM backend; no GPU, no vLLM import."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from tools.quant_kl import components, kl
from tools.quant_kl import vllm_backend as vb


def _lp(logprob, rank):
    return NS(logprob=logprob, rank=rank)


def _plp(k, tokens, rank_tail=False):
    """Fake vLLM prompt_logprobs: None first, then dict id -> (logprob, rank)."""
    out = [None]
    for i in range(1, len(tokens)):
        d = {100 * i + r: _lp(-0.5 * r, r) for r in range(1, k + 1)}
        # the actual next token is appended even when it ranks below k
        d.setdefault(tokens[i], _lp(-9.0, k + 7))
        out.append(d)
    return out


def test_parse_topk_orders_by_rank_and_drops_extra_target():
    tokens = [5, 7, 300, 11]
    ids, logp, tgt = vb.parse_topk(_plp(3, tokens), tokens, 3)
    assert ids.shape == (3, 3) and logp.shape == (3, 3)
    assert ids[0].tolist() == [101, 102, 103]
    assert np.allclose(logp[0], [-0.5, -1.0, -1.5])
    assert tgt[0] == pytest.approx(-9.0)  # token 7 is not in the top 3


def test_parse_topk_target_in_topk_uses_its_logprob():
    tokens = [5, 101, 202]  # next tokens equal rank-1 id of rows 1 and 2
    _ids, _logp, tgt = vb.parse_topk(_plp(2, tokens), tokens, 2)
    assert tgt[0] == pytest.approx(-0.5)
    assert tgt[1] == pytest.approx(-1.0)  # 202 is rank 2 of row 2


def test_parse_topk_rejects_missing_first_none_and_bad_ranks():
    tokens = [1, 2, 3]
    plp = _plp(2, tokens)
    with pytest.raises(ValueError):
        vb.parse_topk(plp[1:] + [None], tokens, 2)
    plp[1] = {7: _lp(-1.0, 1)}
    with pytest.raises(ValueError):
        vb.parse_topk(plp, tokens, 2)


def test_parse_scored_takes_id_logprobs_and_argmax():
    tokens = [1, 2, 3]
    plp = [None, {99: _lp(-0.1, 1), 2: _lp(-3.0, 9)}, {12: _lp(-0.2, 1), 3: _lp(-5.0, 20)}]
    logp, argmax, tgt = vb.parse_scored(plp, [[-1.0, -2.0], [-0.2, -0.9]], tokens)
    assert np.allclose(logp, [[-1.0, -2.0], [-0.2, -0.9]])
    assert argmax.tolist() == [99, 12]
    assert np.allclose(tgt, [-3.0, -5.0])


def test_parse_scored_rejects_bad_shape_and_nonfinite():
    plp = [None, {99: _lp(-0.1, 1), 2: _lp(-3.0, 9)}]
    with pytest.raises(ValueError, match="shape"):
        vb.parse_scored(plp, np.zeros((2, 2)), [1, 2])
    with pytest.raises(ValueError, match="non-finite"):
        vb.parse_scored(plp, np.array([[-1.0, -np.inf]]), [1, 2])


def test_roundtrip_identical_logprobs_give_zero_kl():
    tokens = [1, 5, 9, 4]
    _ids, logp, _ = vb.parse_topk(_plp(4, tokens), tokens, 4)
    # a candidate returning the very same values at the same ids has KL 0
    assert np.allclose(kl.topk_kl(logp, logp), 0.0)


def test_decode_bytes_rules():
    comps = {"routed_experts": {"bytes": 256_000}, "gdn": {"bytes": 10}, "embed": {"bytes": 99},
             "mtp": {"bytes": 5}, "vision": {"bytes": 5}, "ple": {"bytes": 7}}
    cfg = {"text_config": {"num_experts_per_tok": 8, "num_experts": 256, "hidden_size": 2048}}
    d = components.decode_bytes(comps, cfg)
    assert d == {"routed_experts": 8000, "gdn": 10, "embed": 4096, "mtp": 0, "vision": 0, "ple": None}
