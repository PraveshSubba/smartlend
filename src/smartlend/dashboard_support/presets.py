"""Example applicants and the mapping between form widgets and the API payload. No Streamlit import."""
from __future__ import annotations

PRESETS: dict[str, dict] = {
    "Low-risk salaried": {
        "application_ref": "DEMO-LOW", "age_at_application": 42, "employment_type": "salaried",
        "business_vintage_yrs": None, "monthly_income": 120000.0, "bureau_score": 810, "active_loans_count": 1,
        "existing_monthly_obligations": 8000.0, "previous_defaults_count": 0, "previous_delinquency_count": 0,
        "vehicle_category": "passenger_car", "vehicle_value": 1200000.0, "vehicle_age": 0,
        "principal_amount": 800000.0, "tenure_months": 48, "interest_rate_pct": 9.5},
    "Typical transport operator": {
        "application_ref": "DEMO-001", "age_at_application": 38, "employment_type": "transport_operator",
        "business_vintage_yrs": 6.0, "monthly_income": 60000.0, "bureau_score": 690, "active_loans_count": 1,
        "existing_monthly_obligations": 5000.0, "previous_defaults_count": 0, "previous_delinquency_count": 1,
        "vehicle_category": "light_commercial", "vehicle_value": 900000.0, "vehicle_age": 0,
        "principal_amount": 700000.0, "tenure_months": 48, "interest_rate_pct": 13.5},
    "Higher-risk profile": {
        "application_ref": "DEMO-HIGH", "age_at_application": 33, "employment_type": "transport_operator",
        "business_vintage_yrs": 2.0, "monthly_income": 90000.0, "bureau_score": 575, "active_loans_count": 2,
        "existing_monthly_obligations": 6000.0, "previous_defaults_count": 1, "previous_delinquency_count": 3,
        "vehicle_category": "heavy_commercial", "vehicle_value": 2800000.0, "vehicle_age": 3,
        "principal_amount": 2300000.0, "tenure_months": 60, "interest_rate_pct": 17.0},
}


def state_from_api(p: dict) -> dict:
    """API payload -> form widget state."""
    return {
        "f_ref": p.get("application_ref") or "", "f_age": int(p["age_at_application"]), "f_emp": p["employment_type"],
        "f_income_known": p.get("monthly_income") is not None, "f_income": float(p.get("monthly_income") or 60000.0),
        "f_vintage_known": p.get("business_vintage_yrs") is not None,
        "f_vintage": float(p.get("business_vintage_yrs") or 5.0),
        "f_bureau_known": p.get("bureau_score") is not None, "f_bureau": int(p.get("bureau_score") or 700),
        "f_active": int(p["active_loans_count"]), "f_obl": float(p["existing_monthly_obligations"]),
        "f_pdef": int(p["previous_defaults_count"]), "f_pdel": int(p["previous_delinquency_count"]),
        "f_cat": p["vehicle_category"], "f_vval": float(p["vehicle_value"]), "f_vage": int(p["vehicle_age"]),
        "f_principal": float(p["principal_amount"]), "f_tenure": int(p["tenure_months"]),
        "f_rate": float(p["interest_rate_pct"])}


def api_from_state(s) -> dict:
    """Form widget state -> API payload (unknown values become null)."""
    return {
        "application_ref": s["f_ref"] or None, "age_at_application": int(s["f_age"]),
        "employment_type": s["f_emp"],
        "business_vintage_yrs": float(s["f_vintage"]) if s["f_vintage_known"] else None,
        "monthly_income": float(s["f_income"]) if s["f_income_known"] else None,
        "bureau_score": int(s["f_bureau"]) if s["f_bureau_known"] else None,
        "active_loans_count": int(s["f_active"]), "existing_monthly_obligations": float(s["f_obl"]),
        "previous_defaults_count": int(s["f_pdef"]), "previous_delinquency_count": int(s["f_pdel"]),
        "vehicle_category": s["f_cat"], "vehicle_value": float(s["f_vval"]), "vehicle_age": int(s["f_vage"]),
        "principal_amount": float(s["f_principal"]), "tenure_months": int(s["f_tenure"]),
        "interest_rate_pct": float(s["f_rate"])}