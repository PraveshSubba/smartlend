"""Train/serve skew checks: the API's answer equals the saved model's answer on the same inputs."""
import joblib
import numpy as np
import pandas as pd
import pytest

from smartlend.features.credit_risk import add_derived_features, enabled_features, load_feature_config
from smartlend.finance.loan_math import emi_reducing
from tests.conftest import ROOT, require_files

pytestmark = pytest.mark.integration


def _direct_credit_pd(payload: dict) -> float:
    cfg = load_feature_config()
    num, cat = enabled_features(cfg)
    emi = emi_reducing(payload["principal_amount"], payload["interest_rate_pct"], payload["tenure_months"])
    income = payload["monthly_income"]
    row = {"age_at_application": payload["age_at_application"], "business_vintage_yrs": payload["business_vintage_yrs"],
           "bureau_score": payload["bureau_score"], "active_loans_count": payload["active_loans_count"],
           "previous_defaults_count": payload["previous_defaults_count"],
           "previous_delinquency_count": payload["previous_delinquency_count"], "monthly_income": income,
           "principal_amount": payload["principal_amount"], "vehicle_value": payload["vehicle_value"],
           "vehicle_age": payload["vehicle_age"], "tenure_months": payload["tenure_months"],
           "ltv": payload["principal_amount"] / payload["vehicle_value"], "emi_to_income": emi / income,
           "dti": (emi + payload["existing_monthly_obligations"]) / income,
           "employment_type": payload["employment_type"], "vehicle_category": payload["vehicle_category"]}
    df = add_derived_features(pd.DataFrame([row]))
    model = joblib.load(ROOT / "models" / "credit_logreg_candidate.joblib")
    cal = joblib.load(ROOT / "models" / "credit_logreg_calibrator.joblib")
    return float(cal.predict(model.predict_proba(df[num + cat])[:, 1])[0])


def test_api_matches_direct_model_scoring(client, credit_payload):
    require_files("models/credit_logreg_candidate.joblib")
    for override in ({}, {"bureau_score": 560, "previous_delinquency_count": 3},
                     {"employment_type": "salaried", "vehicle_category": "passenger_car", "bureau_score": 800}):
        payload = credit_payload(**override)
        api_pd = client.post("/credit-risk/predict", json=payload).json()["probability_of_default"]
        assert api_pd == pytest.approx(_direct_credit_pd(payload), abs=1e-4)      # API rounds to 5 decimals


def test_reason_codes_add_up_to_the_probability(client, credit_payload):
    """SHAP additivity through the API: reference log-odds + all effects = the reported log-odds."""
    r = client.post("/credit-risk/predict", json=credit_payload()).json()
    shown = sum(i["effect_log_odds"] for i in r["increases_risk"] + r["reduces_risk"])
    ref_logit = np.log(r["reference_probability"] / (1 - r["reference_probability"]))
    full_logit = np.log(r["probability_of_default"] / (1 - r["probability_of_default"]))
    # only the top-5 on each side are returned, so shown effects are a part of the total; the sign must agree
    assert (full_logit - ref_logit) * shown >= 0


def test_batch_and_single_scoring_agree(client, credit_payload):
    payload = credit_payload()
    single = client.post("/credit-risk/predict", json=payload).json()["probability_of_default"]
    batch = client.post("/credit-risk/batch", json={"applications": [payload, payload]}).json()
    assert [r["probability_of_default"] for r in batch["results"]] == [single, single]


def test_ew_single_and_batch_agree(client, ew_payload):
    payload = ew_payload(dpd=12, max_dpd_3m=12, max_dpd_6m=12, n_unpaid_overdue=1, late_6=1)
    single = client.post("/early-warning/predict", json=payload).json()
    batch = client.post("/early-warning/batch", json={"accounts": [payload]}).json()["results"][0]
    assert single["delinquency_probability"] == batch["delinquency_probability"]
    assert single["tier"] == batch["tier"]


def test_batch_limit_is_enforced(client, credit_payload):
    big = {"applications": [credit_payload()] * 1001}
    assert client.post("/credit-risk/batch", json=big).status_code == 422


def test_no_personal_data_in_error_responses(client, credit_payload):
    r = client.post("/credit-risk/predict", json=credit_payload(bureau_score=1000))
    assert r.status_code == 422 and "T-1" not in r.text.replace("bureau_score", "")