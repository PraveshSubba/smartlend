import numpy as np
import pandas as pd

from smartlend.eda.stats import chi2_independence, clt_demo, rate_table, wilson_ci


def test_wilson_ci_brackets_estimate():
    lo, hi = wilson_ci(70, 1000)
    assert 0 <= lo < 0.07 < hi <= 1


def test_rate_table_respects_order_and_counts():
    df = pd.DataFrame({"g": ["b", "a", "a", "b", "b"], "y": [1, 0, 1, 1, 0]})
    t = rate_table(df, "g", label="y", order=["b", "a"])
    assert list(t["g"]) == ["b", "a"]
    assert t.loc[t["g"] == "a", "n"].item() == 2


def test_cramers_v_perfect_association():
    df = pd.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "y": [1] * 50 + [0] * 50})
    assert chi2_independence(df, "g", "y")["cramers_v"] > 0.99


def test_clt_standard_error_matches_theory():
    values = np.random.default_rng(0).lognormal(size=5000)
    out = clt_demo(values, sample_sizes=(100,), reps=1000)
    ratio = out["std_of_means"][0] / out["theoretical_se"][0]
    assert 0.9 < ratio < 1.1