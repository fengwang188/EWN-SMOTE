import numpy as np
import pytest
from ewn_smote import EWNSMOTE

def test_duplicate_observations_and_tie_order():
    points = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    pairs, _ = EWNSMOTE._construct_unique_minority_pairs(points, 1)
    assert pairs == [(0, 1), (0, 2), (0, 3)]
    assert all(i != j for i, j in pairs)
    assert len(set(pairs)) == len(pairs)
    assert (0, 1) in pairs  # Distinct observations at identical coordinates survive.


def test_native_no_candidate_and_one_minority_fallbacks():
    for count in [1, 2]:
        X = np.r_[np.full((10, 2), 5.0), np.zeros((count, 2))]
        y = np.r_[np.zeros(10, int), np.ones(count, int)]
        sampler = EWNSMOTE(k1=0, k2=0)
        xr, yr = sampler.fit_resample(X, y)
        np.testing.assert_array_equal(xr, X)
        np.testing.assert_array_equal(yr, y)
        assert sampler.n_generated_ == 0


def test_entropy_degeneracies_and_probability_floor():
    sampler = EWNSMOTE()
    for indicators in [np.zeros((4, 2)), np.ones((4, 2)), np.array([[0.2, 0.8]])]:
        assert sampler._entropy_weight(indicators) == (0.5, 0.5)
    assert sampler._entropy_weight(np.c_[np.ones(4), np.arange(4)]) == (0.0, 1.0)
    values = sampler._build_line_sampling_probabilities(np.array([0.0, 1.0, 1.0]))
    assert np.all(values > 0) and values.sum() == pytest.approx(1.0)
    assert values[1] == values[2]
    assert np.all(sampler._compute_line_structural_risk(np.zeros(4)) == 0)


def test_original_interval_boundaries():
    scores = np.array([np.nextafter(0.3, 0), 0.3, 0.7, np.nextafter(0.7, 1)])
    lo, hi = EWNSMOTE._build_adaptive_interpolation_intervals(scores)
    np.testing.assert_array_equal(lo, [0.1, 0.2, 0.2, 0.3])
    np.testing.assert_array_equal(hi, [0.9, 0.8, 0.8, 0.7])


def test_validation_and_original_observations_preserved():
    with pytest.raises(ValueError):
        EWNSMOTE().fit_resample(np.array([[np.nan], [1]]), np.array([0, 1]))
    with pytest.raises(ValueError):
        EWNSMOTE().fit_resample(np.array([[0], [1], [2]]), np.array([0, 1, 2]))
    sampler = EWNSMOTE()
    assert (sampler.k, sampler.k1, sampler.k2, sampler.eps) == (5, 3, 5, 1e-8)

def test_repeated_seed_and_original_rows():
    rng = np.random.default_rng(8)
    X = np.r_[rng.normal(2, 0.6, (60, 3)), rng.normal(0, 0.2, (16, 3))]
    y = np.r_[np.zeros(60, dtype=int), np.ones(16, dtype=int)]
    a, b = EWNSMOTE(random_state=7), EWNSMOTE(random_state=7)
    xa, ya = a.fit_resample(X, y)
    xb, yb = b.fit_resample(X, y)
    np.testing.assert_array_equal(xa, xb)
    np.testing.assert_array_equal(ya, yb)
    np.testing.assert_array_equal(xa[:len(X)], X)
    np.testing.assert_array_equal(ya[:len(y)], y)
    assert a.n_generated_ == 44
