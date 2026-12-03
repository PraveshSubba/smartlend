import numpy as np
import pytest

from smartlend.evaluation.metrics import (
    capture_at_top, decile_table, evaluate_scores, ks_statistic, threshold_report,
)
from smartlend.evaluation.metrics import paired_bootstrap_diff


def test_paired_bootstrap_identical_scores_centres_on_zero():
    rng = np.random.default_rng(3)
    y = (rng.random(2000) < 0.1).astype(int)
    p = rng.random(2000)
    r = paired_bootstrap_diff(y, p, p, "roc_auc", n_boot=100)
    assert r["diff"] == 0 and r["ci_low"] <= 0 <= r["ci_high"]


def test_paired_bootstrap_detects_better_scorer():
    rng = np.random.default_rng(4)
    y = (rng.random(3000) < 0.1).astype(int)
    good = y * 0.4 + rng.random(3000) * 0.6
    bad = rng.random(3000)
    r = paired_bootstrap_diff(y, good, bad, "roc_auc", n_boot=200)
    assert r["ci_low"] > 0
def test_perfect_ranker():
    y = np.array([0] * 90 + [1] * 10)
    p = np.concatenate([np.linspace(0, 0.4, 90), np.linspace(0.6, 1, 10)])
    m = evaluate_scores(y, p)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["gini"] == pytest.approx(1.0)
    assert m["ks"] == pytest.approx(1.0)
    assert m["recall_top_10pct"] == pytest.approx(1.0)


def test_random_ranker_has_no_lift():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.07).astype(int)
    p = rng.random(20000)
    m = evaluate_scores(y, p)
    assert m["roc_auc"] == pytest.approx(0.5, abs=0.03)
    assert capture_at_top(y, p, 0.10)["lift"] == pytest.approx(1.0, abs=0.2)


def test_threshold_report_counts():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.1])
    r = threshold_report(y, p, 0.5)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 2)
    assert r["precision"] == pytest.approx(0.5)
    assert r["specificity"] == pytest.approx(2 / 3)
    assert r["accuracy"] == pytest.approx(0.6)


def test_accuracy_misleads_on_rare_events():
    y = np.array([1] * 7 + [0] * 93)
    r = threshold_report(y, np.zeros(100), 0.5)      # flag nobody
    assert r["accuracy"] == pytest.approx(0.93) and r["recall"] == 0.0


def test_decile_table_consistency():
    rng = np.random.default_rng(1)
    y = (rng.random(1000) < 0.1).astype(int)
    p = np.clip(y * 0.3 + rng.random(1000) * 0.5, 0, 1)
    t = decile_table(y, p)
    assert t["n"].sum() == 1000
    assert t["cum_recall"].iloc[-1] == pytest.approx(1.0)
    assert t["mean_predicted"].is_monotonic_decreasing


def test_ks_bounds():
    y = np.array([0, 0, 1, 1])
    assert 0 <= ks_statistic(y, np.array([0.1, 0.2, 0.3, 0.4])) <= 1


def test_evaluate_scores_accepts_rule_scores_outside_unit_interval():
    y = np.array([0, 0, 1, 1, 0, 1])
    m = evaluate_scores(y, np.array([0, 3, 25, 29, 1, 10]))
    assert m["roc_auc"] > 0.9 and np.isnan(m["brier"])