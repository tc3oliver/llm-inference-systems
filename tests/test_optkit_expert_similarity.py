import numpy as np
import pytest

from tools.optkit.expert_similarity import (
    aligned_cosine, bf16_to_f32, center_gram, coact_cosine, cosine_from_gram, gram,
    nearest_stats, neuron_features, relative_nn_distance,
)


def test_bf16_roundtrip():
    x = np.array([1.0, -2.5, 0.15625], np.float32)
    assert np.array_equal(bf16_to_f32((x.view(np.uint32) >> 16).astype(np.uint16)), x)


def test_cosine_duplicates_orthogonal_and_distance():
    x = np.eye(4, 6, dtype=np.float32)
    x[3] = x[0]  # expert 3 duplicates expert 0
    g = gram(x)
    c = cosine_from_gram(g)
    assert np.isclose(c[0, 3], 1) and np.isclose(c[0, 1], 0)
    s = nearest_stats(c)
    assert s["pairs_above"]["0.8"] == 1 and np.isclose(s["nn_max"], 1)
    rel = relative_nn_distance(g)
    assert np.isclose(rel[0], 0) and np.isclose(rel[1], np.sqrt(2))


def test_centering_removes_shared_component():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 200)).astype(np.float32) + 10 * rng.normal(size=(1, 200)).astype(np.float32)
    raw = cosine_from_gram(gram(x))
    cen = cosine_from_gram(center_gram(gram(x)))
    assert raw[0, 1] > 0.9 and abs(cen[0, 1]) < 0.5
    xc = x - x.mean(0)
    assert np.isclose(cen[0, 1], xc[0] @ xc[1] / np.linalg.norm(xc[0]) / np.linalg.norm(xc[1]), atol=1e-4)


def test_coact_cosine():
    co = np.array([[4, 2, 0], [2, 4, 0], [0, 0, 0]])
    c = coact_cosine(co)
    assert np.isclose(c[0, 1], 0.5) and c[0, 2] == 0


def test_aligned_cosine_recovers_permuted_neurons():
    pytest.importorskip("scipy")
    rng = np.random.default_rng(1)
    a = rng.normal(size=(16, 24)).astype(np.float32)
    perm = rng.permutation(16)
    assert np.isclose(aligned_cosine(a, a[perm]), 1, atol=1e-5)
    assert abs(float((a * a[perm]).sum() / np.linalg.norm(a) ** 2)) < 0.5  # unaligned is not


def test_neuron_features_shape():
    gu, dn = np.zeros((8, 3)), np.zeros((3, 4))
    assert neuron_features(gu, dn).shape == (4, 9)


def test_function_distance_and_row():
    from tools.optkit.expert_function import layer_row, output_distance

    rng = np.random.default_rng(0)
    o = rng.normal(size=(5, 400))
    o[4] = o[0] * 2  # same direction, twice the norm
    g = o @ o.T
    d = output_distance(g)
    assert np.isclose(d[1, 2], np.sqrt(2), atol=0.15)
    # |o0-o4|^2 = |o0|^2, mean squared norm = 2.5|o0|^2
    assert np.isclose(d[0, 4], np.sqrt(1 / 2.5))
    row = layer_row(3, g, 10)
    assert row["layer"] == 3 and row["experts_below"]["0.8"] == 2
