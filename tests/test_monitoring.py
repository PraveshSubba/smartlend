import numpy as np
import pandas as pd
import pytest

from smartlend.monitoring.checks import auc_check, calibration_check, consecutive, overall_status
from smartlend.monitoring.psi import PsiBinner, fit_binners, psi_from_counts, psi_status, psi_table


def test_psi_known_value():
    v = psi_from_counts(pd.Series({"a": 50, "b": 50}), pd.Series({"a": 70, "b": 30}))
    assert v == pytest.approx(0.2 * np.log(1.4) - 0.2 * np.log(0.6), abs=1e-6)


def test_psi_same_distribution_is_near_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(size=20000))
    b = PsiBinner().fit(ref)
    assert b.psi(pd.Series(rng.normal(size=5000))) < 0.01
    assert b.psi(pd.Series(rng.normal(loc=1.0, size=5000))) > 0.25


def test_missingness_jump_is_detected():
    rng = np.random.default_rng(1)
    ref = pd.Series(np.where(rng.random(10000) < 0.10, np.nan, rng.normal(size=10000)))
    cur = pd.Series(np.where(rng.random(10000) < 0.50, np.nan, rng.normal(size=10000)))
    assert PsiBinner().fit(ref).psi(cur) > 0.25


def test_unseen_category_gives_finite_large_psi():
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    cur = pd.Series(["a"] * 40 + ["b"] * 40 + ["c"] * 20)
    v = PsiBinner().fit(ref).psi(cur)
    assert np.isfinite(v) and v > 0.25


def test_psi_table_covers_all_features():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x": rng.normal(size=5000), "c": rng.choice(["u", "v"], 5000)})
    t = psi_table(fit_binners(df, ["x", "c"]), df.sample(1000, random_state=0))
    assert list(t.index) == ["x", "c"] and (t < 0.05).all()


def test_psi_status_thresholds():
    assert [psi_status(v, 0.1, 0.25) for v in (0.05, 0.1, 0.2, 0.3)] == ["green", "green", "amber", "red"]
    assert psi_status(float("nan"), 0.1, 0.25) == "n/a"


def test_calibration_flag_needs_both_statistical_and_practical_significance():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.02, 0.2, 20000)
    assert calibration_check((rng.random(20000) < p).astype(int), p)["flag"] is False
    y_big = np.r_[np.ones(2000), np.zeros(18000)]
    assert calibration_check(y_big, np.full(20000, 0.05))["flag"] is True          # 2x under-prediction, n large
    y_small = np.r_[np.ones(5), np.zeros(45)]
    assert calibration_check(y_small, np.full(50, 0.05))["flag"] is False           # same ratio, but n=50: noise


def test_auc_check_requires_enough_positives():
    rng = np.random.default_rng(4)
    y = (rng.random(3000) < 0.1).astype(int)
    s = y * 0.5 + rng.random(3000)
    assert auc_check(y, s, 0.9, 0.03, min_positives=10_000)["enough_data"] is False
    r = auc_check(y, s, ref_auc=0.99, max_drop=0.03, min_positives=100)
    assert r["enough_data"] and r["flag"] is True


def test_consecutive_and_overall_status():
    assert consecutive([True, False, True, True, True], 2) == [False, False, False, True, True]
    assert overall_status(["green", "amber", "n/a"]) == "amber"
    assert overall_status(["amber", "red"]) == "red"