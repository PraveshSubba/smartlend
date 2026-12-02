import numpy as np
import pandas as pd
import pytest

from smartlend.features.credit_risk import (
    add_derived_features, build_preprocessor, enabled_features, load_feature_config,
)
from smartlend.features.leakage import audit_split
from smartlend.features.splits import time_split


def test_derived_features_keep_missing_as_nan():
    df = pd.DataFrame({
        "monthly_income": [50_000.0, np.nan], "principal_amount": [500_000.0, 300_000.0],
        "vehicle_value": [700_000.0, 400_000.0], "bureau_score": [720.0, np.nan],
        "previous_defaults_count": [0, 1], "previous_delinquency_count": [2, 0],
    })
    out = add_derived_features(df)
    assert np.isnan(out.loc[1, "log_monthly_income"])
    assert list(out["is_new_to_credit"]) == [0, 1]
    assert list(out["has_prior_default"]) == [0, 1]
    assert list(out["has_prior_delinquency"]) == [1, 0]


def _toy_time_frame():
    dates = pd.to_datetime(["2022-01-15", "2022-12-31", "2023-01-01", "2023-09-30", "2023-10-01", "2024-02-01"])
    return pd.DataFrame({"loan_id": range(6), "disbursement_date": dates})


def test_time_split_ordering_and_disjointness():
    tr, va, te = time_split(_toy_time_frame(), "disbursement_date", "2022-12-31", "2023-09-30")
    assert list(tr["loan_id"]) == [0, 1] and list(va["loan_id"]) == [2, 3] and list(te["loan_id"]) == [4, 5]
    assert tr["disbursement_date"].max() < va["disbursement_date"].min()


def test_time_split_purge_drops_boundary_rows():
    tr, va, te = time_split(_toy_time_frame(), "disbursement_date", "2022-12-31", "2023-09-30", purge_months=1)
    assert 2 not in set(va["loan_id"])        # inside the purge gap after train_end
    assert 4 not in set(te["loan_id"])        # inside the purge gap after valid_end


def test_preprocessor_uses_training_statistics_only():
    train = pd.DataFrame({"x": [10.0, 10.0, 10.0, np.nan], "c": ["a", "a", "b", "b"]})
    valid = pd.DataFrame({"x": [1000.0, np.nan], "c": ["a", "b"]})
    pre = build_preprocessor(["x"], ["c"]).fit(train)
    out = pre.transform(valid)
    assert out["x"].iloc[1] == 10.0                      # train median, not the validation median
    assert out["missingindicator_x"].iloc[1] == 1


def test_unknown_category_does_not_crash():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "c": ["a", "a", "b", "b"]})
    pre = build_preprocessor(["x"], ["c"]).fit(train)
    out = pre.transform(pd.DataFrame({"x": [1.0], "c": ["zzz"]}))
    assert out[["c_a", "c_b"]].to_numpy().sum() == 0


def test_default_config_excludes_pricing_and_geography():
    cfg = load_feature_config()
    num, cat = enabled_features(cfg)
    assert "interest_rate_pct" not in num and "region" not in cat
    assert not set(num + cat) & set(cfg["excluded"])


def test_audit_detects_overlap_and_forbidden_features():
    df = _toy_time_frame()
    problems = audit_split(df.iloc[:3], df.iloc[2:5], df.iloc[5:], id_col="loan_id",
                           time_col="disbursement_date", features=["defaulted_12m"],
                           forbidden=["defaulted_12m"])
    assert any("overlap" in p for p in problems)
    assert any("forbidden" in p for p in problems)