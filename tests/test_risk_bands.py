import numpy as np
import pytest

from smartlend.evaluation.metrics import bootstrap_metric_ci
from smartlend.models.risk_bands import assign_bands, band_table, breakeven_pd, thresholds_from_policy

POLICY = {"lgd": 0.4, "standard_verification": {"cost_inr": 1000, "effectiveness": 0.1},
          "enhanced_review": {"cost_inr": 10000, "effectiveness": 0.25}}


def test_breakeven_formula():
    assert breakeven_pd(10_000, 0.25, 0.4, 700_000) == pytest.approx(10_000 / 70_000)


def test_thresholds_are_ordered():
    t_med, t_high = thresholds_from_policy(POLICY, 700_000)
    assert 0 < t_med < t_high < 1


def test_invalid_policy_raises():
    bad = {**POLICY, "enhanced_review": {"cost_inr": 10, "effectiveness": 0.25}}
    with pytest.raises(ValueError):
        thresholds_from_policy(bad, 700_000)


def test_band_boundaries_are_inclusive_upward():
    b = assign_bands([0.01, 0.035, 0.0349, 0.14, 0.5], 0.035, 0.14)
    assert list(b) == ["low", "medium", "low", "high", "high"]


def test_band_table_counts_and_shares():
    y = np.array([0, 0, 1, 0, 1, 1])
    p = np.array([0.01, 0.02, 0.05, 0.06, 0.3, 0.4])
    t = band_table(y, p, assign_bands(p, 0.035, 0.14))
    assert t["n"].sum() == 6 and t["share"].sum() == pytest.approx(1.0)
    assert t.loc[t["band"] == "high", "observed_rate"].item() == 1.0


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int)
    s = y * 0.3 + rng.random(2000)
    r = bootstrap_metric_ci(y, s, "roc_auc", n_boot=200)
    assert r["ci_low"] <= r["estimate"] <= r["ci_high"]

from smartlend.models.risk_bands import capacity_threshold, final_thresholds


def test_capacity_threshold_hits_target_share():
    p = np.random.default_rng(0).uniform(0, 1, 10000)
    t = capacity_threshold(p, 0.15)
    assert (p >= t).mean() == pytest.approx(0.15, abs=0.01)


def test_final_high_threshold_is_the_stricter_constraint():
    pol = {**POLICY, "review_capacity_share_max": 0.15}
    p = np.random.default_rng(1).uniform(0, 0.3, 10000)
    th = final_thresholds(pol, 700_000, p)
    assert th["t_high"] == max(th["t_high_cost"], th["t_high_capacity"])
    assert th["binding"] == "capacity"
    assert (p >= th["t_high"]).mean() <= 0.16