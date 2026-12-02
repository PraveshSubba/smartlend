import numpy as np
import pytest

from smartlend.models.calibration import (
    IsotonicCalibrator, PlattCalibrator, calibration_slope_intercept,
    expected_calibration_error, make_calibrator,
)


def _overconfident(n=40000, seed=0):
    rng = np.random.default_rng(seed)
    true_logit = rng.normal(-3, 1.2, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-true_logit))).astype(int)
    raw = 1 / (1 + np.exp(-(2.0 * true_logit + 1.0)))      # too spread out and biased upward
    return y, raw


def test_platt_fixes_overconfidence():
    y, raw = _overconfident()
    fixed = PlattCalibrator().fit(raw, y).predict(raw)
    assert expected_calibration_error(y, fixed) < expected_calibration_error(y, raw) / 3
    assert calibration_slope_intercept(y, fixed)[0] == pytest.approx(1.0, abs=0.1)


def test_isotonic_is_monotone():
    y, raw = _overconfident()
    iso = IsotonicCalibrator().fit(raw, y)
    grid = np.linspace(raw.min(), raw.max(), 200)
    assert np.all(np.diff(iso.predict(grid)) >= -1e-12)


def test_well_calibrated_scores_have_unit_slope():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.5, 50000)
    y = (rng.random(50000) < p).astype(int)
    assert calibration_slope_intercept(y, p)[0] == pytest.approx(1.0, abs=0.1)


def test_make_calibrator_rejects_unknown_name():
    with pytest.raises(ValueError):
        make_calibrator("bogus")