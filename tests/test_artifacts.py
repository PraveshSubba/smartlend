"""Contracts between phases: saved files agree with each other and with the code. No database needed."""
import json

import pandas as pd
import pytest
import yaml

from tests.conftest import ROOT, require_files

pytestmark = pytest.mark.integration


def _json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_credit_thresholds_in_policy_are_ordered_and_frozen():
    require_files("reports/credit_calibration.json")
    c = _json("reports/credit_calibration.json")
    assert 0 < c["t_medium"] < c["t_high"] < 1
    assert c["binding"] in {"capacity", "cost"}


def test_credit_model_features_match_feature_config():
    require_files("models/credit_logreg_candidate.joblib")
    import joblib

    from smartlend.features.credit_risk import enabled_features, load_feature_config
    num, cat = enabled_features(load_feature_config())
    model = joblib.load(ROOT / "models" / "credit_logreg_candidate.joblib")
    seen = list(model.named_steps["prep"].feature_names_in_)
    assert set(seen) == set(num + cat)


def test_credit_datasets_pass_leakage_audit_again():
    require_files("data/processed/credit_risk_train.parquet", "data/processed/credit_risk_valid.parquet",
                  "data/processed/credit_risk_test.parquet")
    from smartlend.features.credit_risk import enabled_features, load_feature_config
    from smartlend.features.leakage import audit_split
    cfg = load_feature_config()
    num, cat = enabled_features(cfg)
    parts = [pd.read_parquet(ROOT / f"data/processed/credit_risk_{n}.parquet") for n in ("train", "valid", "test")]
    problems = audit_split(*parts, id_col="loan_id", time_col="disbursement_date", features=num + cat,
                           forbidden=list(cfg["excluded"]))
    assert problems == []


def test_credit_split_sizes_and_default_rates_are_stable():
    require_files("data/processed/credit_risk_train.parquet")
    tr = pd.read_parquet(ROOT / "data/processed/credit_risk_train.parquet")
    assert len(tr) > 10_000 and 0.05 < tr["defaulted_12m"].mean() < 0.09


def test_ew_datasets_pass_audit_with_label_horizon_gap():
    require_files("data/processed/ew_train.parquet", "data/processed/ew_valid.parquet", "data/processed/ew_test.parquet")
    from smartlend.features.credit_risk import enabled_features
    from smartlend.features.early_warning import audit_ew_split, load_ew_config
    cfg = load_ew_config()
    num, cat = enabled_features(cfg)
    parts = [pd.read_parquet(ROOT / f"data/processed/ew_{n}.parquet") for n in ("train", "valid", "test")]
    problems = audit_ew_split(*parts, time_col="as_of_date", features=num + cat,
                              forbidden=list(cfg["excluded"]), horizon_days=cfg["label"]["horizon_days"])
    assert problems == []


def test_ew_eligibility_rule_holds_in_saved_data():
    require_files("data/processed/ew_test.parquet")
    te = pd.read_parquet(ROOT / "data/processed/ew_test.parquet")
    assert te["dpd"].max() <= 29                       # accounts already 30+ are outside the population


def test_selection_and_policy_files_are_consistent():
    require_files("reports/ew_selection.json", "models/ew_champion_calibrator.joblib")
    sel = _json("reports/ew_selection.json")
    assert (ROOT / "models" / f"ew_{sel['champion']}_candidate.joblib").exists()
    pol = yaml.safe_load((ROOT / "configs" / "ew_policy.yaml").read_text(encoding="utf-8"))
    shares = [t["top_share"] for t in pol["tiers"]]
    assert shares == sorted(shares) and 0 < shares[-1] < 1


def test_sealed_test_flags_exist():
    """Both test sets were evaluated exactly once; the guard files record it."""
    require_files("reports/credit_test_summary.json", "reports/ew_test_summary.json")
    assert (ROOT / "reports" / ".test_evaluated").exists()
    assert (ROOT / "reports" / ".ew_test_evaluated").exists()


def test_policy_actions_never_prescribe_coercion():
    pol = yaml.safe_load((ROOT / "configs" / "ew_policy.yaml").read_text(encoding="utf-8"))
    text = json.dumps(pol).lower()
    for word in ("repossess", "seize", "legal notice", "threat", "harass"):
        assert word not in text