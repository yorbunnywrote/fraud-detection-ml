"""Своя калибровка (PAV, Platt) против scikit-learn."""

import json

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from fraudscore.numpy_impl.isotonic import (
    IsotonicCalibrator, PlattCalibrator, calibrator_from_dict, pav,
)


def _scores(n=5000, seed=0, ties=False):
    rng = np.random.default_rng(seed)
    s = rng.beta(0.6, 6, n)
    if ties:
        s = np.round(s, 2)                 # много одинаковых скоров
    y = (rng.random(n) < np.clip(1.6 * s ** 1.3, 0, 1)).astype(int)   # скор смещён относительно вероятности
    return s, y


def test_pav_small_example():
    np.testing.assert_allclose(pav([1, 3, 2, 4]), [1, 2.5, 2.5, 4])
    np.testing.assert_allclose(pav([3, 2, 1]), [2, 2, 2])
    np.testing.assert_allclose(pav([1, 2, 3]), [1, 2, 3])
    np.testing.assert_allclose(pav([2, 0], w=[3, 1]), [1.5, 1.5])


@pytest.mark.parametrize("ties", [False, True])
def test_isotonic_matches_sklearn(ties):
    s, y = _scores(ties=ties)
    ours = IsotonicCalibrator().fit(s, y)
    ref = IsotonicRegression(out_of_bounds="clip").fit(s, y)
    grid = np.concatenate([s, np.linspace(-0.1, 1.1, 501)])
    np.testing.assert_allclose(ours.predict(grid), ref.predict(grid), atol=1e-10)


def test_isotonic_with_weights_matches_sklearn():
    s, y = _scores(n=2000, seed=3)
    w = np.random.default_rng(1).uniform(0.5, 3, len(s))
    ours = IsotonicCalibrator().fit(s, y, sample_weight=w)
    ref = IsotonicRegression(out_of_bounds="clip").fit(s, y, sample_weight=w)
    np.testing.assert_allclose(ours.predict(s), ref.predict(s), atol=1e-10)


def test_isotonic_is_monotone_and_bounded():
    s, y = _scores(seed=5)
    c = IsotonicCalibrator().fit(s, y)
    p = c.predict(np.sort(s))
    assert (np.diff(p) >= -1e-12).all()
    assert p.min() >= 0 and p.max() <= 1
    assert len(c.x_thresholds_) < len(np.unique(s))      # постоянные участки сжаты до концов


def test_platt_matches_sklearn():
    s, y = _scores(seed=7)
    ours = PlattCalibrator().fit(s, y)
    z = np.log(np.clip(s, 1e-7, 1 - 1e-7) / (1 - np.clip(s, 1e-7, 1 - 1e-7))).reshape(-1, 1)
    ref = LogisticRegression(C=1e6, max_iter=1000, tol=1e-10).fit(z, y)
    assert ours.a_ == pytest.approx(ref.coef_[0, 0], abs=1e-4)
    assert ours.b_ == pytest.approx(ref.intercept_[0], abs=1e-4)


@pytest.mark.parametrize("cls", [IsotonicCalibrator, PlattCalibrator])
def test_calibrator_json_roundtrip(cls):
    s, y = _scores(seed=9)
    c = cls().fit(s, y)
    back = calibrator_from_dict(json.loads(json.dumps(c.to_dict())))
    np.testing.assert_allclose(back.predict(s), c.predict(s), atol=1e-12)


def test_calibration_improves_brier_on_miscalibrated_score():
    s, y = _scores(n=20000, seed=11)
    fit, hold = slice(0, 10000), slice(10000, None)
    brier = lambda p: float(np.mean((p - y[hold]) ** 2))          # noqa: E731
    raw = brier(s[hold])
    for cls in (IsotonicCalibrator, PlattCalibrator):
        assert brier(cls().fit(s[fit], y[fit]).predict(s[hold])) < raw
