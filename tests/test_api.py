import pytest


def test_health_ready_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready"
    info = client.get("/model-info").json()
    assert "SIMULATED" in info["disclaimer"]
    assert info["credit_risk"]["thresholds"]["medium"] < info["credit_risk"]["thresholds"]["high"]
    assert set(info["early_warning"]["reference_score_cutoffs"]) == {"tier_1", "tier_2", "tier_3"}


def test_credit_predict_structure_and_notice(client, credit_payload):
    r = client.post("/credit-risk/predict", json=credit_payload())
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability_of_default"] <= 1
    assert body["risk_band"] in {"low", "medium", "high"}
    assert body["increases_risk"] and body["reduces_risk"]
    assert "human" in body["decision_support_only"].lower()
    assert body["derived_features"]["emi"] > 0 and r.headers["x-request-id"]


def test_better_bureau_score_lowers_risk(client, credit_payload):
    lo = client.post("/credit-risk/predict", json=credit_payload(bureau_score=800)).json()
    hi = client.post("/credit-risk/predict", json=credit_payload(bureau_score=580)).json()
    assert lo["probability_of_default"] < hi["probability_of_default"]


def test_risky_profile_lands_in_a_higher_band_than_safe_profile(client, credit_payload):
    safe = client.post("/credit-risk/predict", json=credit_payload(
        employment_type="salaried", vehicle_category="passenger_car", monthly_income=150000,
        bureau_score=820, previous_delinquency_count=0, principal_amount=500000)).json()
    risky = client.post("/credit-risk/predict", json=credit_payload(
        monthly_income=30000, bureau_score=570, previous_defaults_count=1, previous_delinquency_count=3)).json()
    order = {"low": 0, "medium": 1, "high": 2}
    assert order[risky["risk_band"]] > order[safe["risk_band"]]


def test_missing_income_and_bureau_are_accepted_with_warnings(client, credit_payload):
    r = client.post("/credit-risk/predict", json=credit_payload(monthly_income=None, bureau_score=None))
    assert r.status_code == 200
    body = r.json()
    assert body["derived_features"]["emi_to_income"] is None
    assert len(body["warnings"]) >= 2


@pytest.mark.parametrize("override", [
    {"principal_amount": 950000},            # above vehicle value
    {"bureau_score": 1000},
    {"employment_type": "astronaut"},
    {"tenure_months": 2},
    {"unknown_field": 1},
])
def test_invalid_credit_requests_are_rejected(client, credit_payload, override):
    assert client.post("/credit-risk/predict", json=credit_payload(**override)).status_code == 422


def test_credit_batch_preserves_order_and_counts(client, credit_payload):
    apps = [credit_payload(application_ref="a", bureau_score=800), credit_payload(application_ref="b", bureau_score=580)]
    r = client.post("/credit-risk/batch", json={"applications": apps})
    body = r.json()
    assert r.status_code == 200 and body["count"] == 2
    assert [x["application_ref"] for x in body["results"]] == ["a", "b"]
    assert body["results"][0]["probability_of_default"] < body["results"][1]["probability_of_default"]
    assert sum(body["band_counts"].values()) == 2
    assert client.post("/credit-risk/batch", json={"applications": []}).status_code == 422


def test_ew_late_account_scores_above_clean_account(client, ew_payload):
    clean = client.post("/early-warning/predict", json=ew_payload()).json()
    late = client.post("/early-warning/predict", json=ew_payload(
        dpd=25, dpd_lag1=0, max_dpd_3m=25, max_dpd_6m=25, months_in_arrears_6m=1, late_6=3, avg_days_late_6=10.0,
        max_days_late_6=25.0, n_unpaid_overdue=1, n_ontime_all=9)).json()
    assert late["delinquency_probability"] > clean["delinquency_probability"]
    assert late["early_warning_indicators"] and not clean["early_warning_indicators"]
    assert late["tier"] in {"tier_1", "tier_2", "tier_3"} or late["delinquency_probability"] > 0
    assert clean["tier_method"] == "reference_cutoffs"


def test_ew_rejects_accounts_already_30_plus_and_inconsistent_history(client, ew_payload):
    assert client.post("/early-warning/predict", json=ew_payload(dpd=45)).status_code == 422
    assert client.post("/early-warning/predict", json=ew_payload(dpd=10, max_dpd_3m=5)).status_code == 422


def test_ew_batch_rank_in_batch_assigns_a_single_top_tier(client, ew_payload):
    accounts = [ew_payload(loan_ref=f"L{i}", dpd=d, max_dpd_3m=d, max_dpd_6m=d, n_unpaid_overdue=int(d > 0))
                for i, d in enumerate([0, 0, 5, 12, 27])]
    r = client.post("/early-warning/batch", json={"accounts": accounts, "tier_method": "rank_in_batch"})
    body = r.json()
    assert r.status_code == 200 and body["count"] == 5
    assert body["tier_counts"].get("tier_1") == 1
    assert body["results"][-1]["tier"] == "tier_1"
    assert any("fewer than" in w for w in body["results"][0]["warnings"])