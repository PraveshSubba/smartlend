import numpy as np
import pandas as pd
import pytest

from smartlend.evaluation.ew_metrics import cluster_bootstrap
from smartlend.models.ew_policy import actions_for, assign_tiers, load_ew_policy

TIERS = [{"name": "tier_1", "top_share": 0.02, "action": "A1"},
         {"name": "tier_2", "top_share": 0.05, "action": "A2"},
         {"name": "tier_3", "top_share": 0.10, "action": "A3"}]


def test_assign_tiers_counts_per_month():
    df = pd.DataFrame({"m": ["a"] * 100 + ["b"] * 40,
                       "s": list(np.linspace(0, 1, 100)) + list(np.linspace(0, 1, 40))})
    out = pd.Series(assign_tiers(df, "s", "m", TIERS))
    counts = out.value_counts()
    assert (counts["tier_1"], counts["tier_2"], counts["tier_3"], counts["none"]) == (3, 4, 7, 126)
    top_of_a = df[df["m"] == "a"]["s"].idxmax()
    assert out.loc[top_of_a] == "tier_1"


def test_actions_and_field_visit_flag():
    policy = {"tiers": TIERS, "default_action": "none",
              "field_visit_review": {"min_tier": "tier_1", "min_dpd": 15}}
    actions, review = actions_for(["tier_1", "tier_1", "tier_3", "none"], [20, 5, 20, 20], policy)
    assert actions == ["A1", "A1", "A3", "none"]
    assert review == [True, False, False, False]


def test_default_policy_loads_with_increasing_shares():
    policy = load_ew_policy()
    shares = [t["top_share"] for t in policy["tiers"]]
    assert shares == sorted(shares) and len(set(shares)) == len(shares)


def _clustered(n_loans=300, per_loan=5, seed=0):
    rng = np.random.default_rng(seed)
    loans = np.repeat(np.arange(n_loans), per_loan)
    y = (rng.random(len(loans)) < 0.1).astype(int)
    return loans, y, rng


def test_cluster_bootstrap_identical_scores_centre_on_zero():
    loans, y, rng = _clustered()
    s = rng.random(len(y))
    r = cluster_bootstrap(y, s, loans, score_b=s, metric="pr_auc", n_boot=50)
    assert r["estimate"] == 0 and r["ci_low"] <= 0 <= r["ci_high"]


def test_cluster_bootstrap_detects_better_scorer():
    loans, y, rng = _clustered()
    good, bad = y * 0.4 + rng.random(len(y)) * 0.6, rng.random(len(y))
    r = cluster_bootstrap(y, good, loans, score_b=bad, metric="roc_auc", n_boot=100)
    assert r["ci_low"] > 0

def test_assign_tiers_by_cutoffs():
    from smartlend.models.ew_policy import assign_tiers_by_cutoffs
    cut = {"tier_1": 0.5, "tier_2": 0.2, "tier_3": 0.1}
    out = assign_tiers_by_cutoffs([0.9, 0.5, 0.3, 0.15, 0.01], TIERS, cut)
    assert list(out) == ["tier_1", "tier_1", "tier_2", "tier_3", "none"]