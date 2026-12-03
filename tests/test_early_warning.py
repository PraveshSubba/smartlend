import numpy as np
import pandas as pd
import pytest

from smartlend.evaluation.ew_metrics import monthly_capacity_table
from smartlend.features.early_warning import add_ew_features, audit_ew_split


def _snap():
    return pd.DataFrame({
        "dpd": [0, 15], "dpd_lag1": [np.nan, 0], "dpd_lag2": [np.nan, np.nan], "dpd_lag3": [np.nan, np.nan],
        "n_recent": [0, 4], "late_6": [0, 2], "avg_days_late_6": [np.nan, 6.0], "max_days_late_6": [np.nan, 15],
        "n_due_all": [0, 4], "n_unpaid_overdue": [0, 1], "n_ontime_all": [0, 2],
        "tenure_months": [36, 36], "loan_age_months": [0, 10],
        "outstanding_principal": [500_000.0, 400_000.0], "principal_amount": [500_000.0, 500_000.0],
        "disbursement_date": pd.to_datetime(["2023-05-10", "2022-08-01"]),
    })


def test_features_handle_new_loans_without_history():
    f = add_ew_features(_snap())
    r0, r1 = f.iloc[0], f.iloc[1]
    assert r0["has_instalment_history"] == 0 and r0["late_share_6"] == 0 and r0["ontime_ratio_all"] == 1.0
    assert r0["dpd_change_1m"] == 0 and r0["remaining_instalments"] == 36 and r0["outstanding_ratio"] == 1.0
    assert r1["late_share_6"] == pytest.approx(0.5) and r1["ontime_ratio_all"] == pytest.approx(0.5)
    assert r1["dpd_change_1m"] == 15 and r1["remaining_instalments"] == 26 and r1["outstanding_ratio"] == pytest.approx(0.8)
    assert list(f["vintage_year"]) == [2023, 2022]


def _periods(gap_days: int):
    def frame(start, end):
        return pd.DataFrame({"as_of_date": pd.to_datetime([start, end])})
    return (frame("2023-01-31", "2023-10-31"), frame("2024-01-31", "2024-06-30"),
            frame("2024-06-30", "2025-04-30") if gap_days == 0 else frame("2024-08-31", "2025-04-30"))


def test_audit_requires_gap_of_at_least_the_horizon():
    tr, va, te = _periods(0)
    problems = audit_ew_split(tr, va, te, time_col="as_of_date", features=["dpd"], forbidden=[], horizon_days=60)
    assert any("gap between valid and test" in p for p in problems)
    tr, va, te = _periods(62)
    assert audit_ew_split(tr, va, te, time_col="as_of_date", features=["dpd"], forbidden=[], horizon_days=60) == []


def test_audit_flags_forbidden_features():
    tr, va, te = _periods(62)
    problems = audit_ew_split(tr, va, te, time_col="as_of_date", features=["dpd", "reaches_30dpd_60d"],
                              forbidden=["reaches_30dpd_60d"], horizon_days=60)
    assert any("forbidden" in p for p in problems)


def test_monthly_capacity_table_counts_per_month():
    df = pd.DataFrame({"m": ["a"] * 4 + ["b"] * 4, "s": [0.9, 0.1, 0.8, 0.2, 0.3, 0.9, 0.2, 0.1],
                       "y": [1, 0, 0, 0, 0, 1, 0, 0]})
    t = monthly_capacity_table(df, "s", "y", "m", shares=(0.5,))
    assert t.loc[0, "flagged"] == 4 and t.loc[0, "recall"] == pytest.approx(1.0)
    assert t.loc[0, "precision"] == pytest.approx(0.5)
    assert t.loc[0, "lift"] == pytest.approx(0.5 / 0.25)