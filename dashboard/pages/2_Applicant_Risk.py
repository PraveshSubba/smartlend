import pandas as pd
import streamlit as st

from smartlend.dashboard_support.api_client import ApiError
from smartlend.dashboard_support.constants import BAND_STYLE, EMPLOYMENT_TYPES, VEHICLE_CATEGORIES
from smartlend.dashboard_support.fmt import fmt_pct
from smartlend.dashboard_support.ui import api_client, page_header

page_header("Applicant risk assessment", "\U0001F9FE")
st.write("Enter the application details. The score, band, reasons and next step come from the API.")

with st.form("credit_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        ref = st.text_input("Application reference", "DEMO-001")
        age = st.number_input("Age", 18, 100, 38)
        employment = st.selectbox("Employment type", EMPLOYMENT_TYPES, index=3)
        has_income = st.checkbox("Monthly income documented", True)
        income = st.number_input("Monthly income", 0.0, 10_000_000.0, 60_000.0, step=1_000.0)
        has_vintage = st.checkbox("Years in business known", True)
        vintage = st.number_input("Years in business", 0.0, 80.0, 6.0, step=0.5)
    with c2:
        has_bureau = st.checkbox("Bureau score available", True)
        bureau = st.slider("Bureau score", 300, 900, 690)
        active_loans = st.number_input("Active loans", 0, 50, 1)
        obligations = st.number_input("Existing monthly obligations", 0.0, 10_000_000.0, 5_000.0, step=500.0)
        prev_def = st.number_input("Previous defaults", 0, 50, 0)
        prev_del = st.number_input("Previous delinquent episodes", 0, 200, 1)
    with c3:
        category = st.selectbox("Vehicle category", VEHICLE_CATEGORIES, index=2)
        veh_value = st.number_input("Vehicle value", 1_000.0, 100_000_000.0, 900_000.0, step=10_000.0)
        veh_age = st.number_input("Vehicle age (years)", 0, 40, 0)
        principal = st.number_input("Loan amount", 1_000.0, 100_000_000.0, 700_000.0, step=10_000.0)
        tenure = st.number_input("Tenure (months)", 6, 120, 48)
        rate = st.number_input("Quoted annual rate (%)", 0.0, 60.0, 13.5, step=0.25)
    submitted = st.form_submit_button("Assess risk")

if submitted:
    if principal > veh_value:
        st.error("Loan amount cannot exceed vehicle value.")
    elif has_income and income <= 0:
        st.error("Enter a monthly income above zero, or untick 'Monthly income documented'.")
    else:
        payload = {
            "application_ref": ref or None, "age_at_application": int(age), "employment_type": employment,
            "business_vintage_yrs": float(vintage) if has_vintage else None,
            "monthly_income": float(income) if has_income else None,
            "bureau_score": int(bureau) if has_bureau else None,
            "active_loans_count": int(active_loans), "existing_monthly_obligations": float(obligations),
            "previous_defaults_count": int(prev_def), "previous_delinquency_count": int(prev_del),
            "vehicle_category": category, "vehicle_value": float(veh_value), "vehicle_age": int(veh_age),
            "principal_amount": float(principal), "tenure_months": int(tenure), "interest_rate_pct": float(rate)}
        try:
            with st.spinner("Scoring..."):
                st.session_state["credit_result"] = api_client().credit_predict(payload)
        except ApiError as exc:
            st.session_state.pop("credit_result", None)
            st.error(str(exc))

res = st.session_state.get("credit_result")
if res:
    st.divider()
    m = st.columns(3)
    m[0].metric("Probability of default (90+ DPD within 12 months)", fmt_pct(res["probability_of_default"]))
    m[1].metric("Reference level", fmt_pct(res["reference_probability"]),
                help="Sigmoid of the average log-odds in the training data. The reasons below are measured against it.")
    m[2].metric("Band thresholds", f"{fmt_pct(res['thresholds']['medium'])} / {fmt_pct(res['thresholds']['high'])}",
                help="Medium / high. Set from a cost break-even rule and review capacity, frozen before test evaluation.")
    getattr(st, BAND_STYLE[res["risk_band"]])(f"Risk band: {res['risk_band'].upper()}. {res['suggested_next_step']}")
    for w in res["warnings"]:
        st.warning(w)

    left, right = st.columns(2)
    with left:
        st.markdown("**Increases risk**")
        for it in res["increases_risk"]:
            st.write(f"+ {it['label']}: {it['display_value']} ({it['effect_log_odds']:+.2f})")
    with right:
        st.markdown("**Reduces risk**")
        for it in res["reduces_risk"]:
            st.write(f"- {it['label']}: {it['display_value']} ({it['effect_log_odds']:+.2f})")
    eff = pd.DataFrame([{"factor": i["label"], "effect (log-odds)": i["effect_log_odds"]}
                        for i in res["increases_risk"] + res["reduces_risk"]]).set_index("factor")
    st.bar_chart(eff)
    st.caption(res["explanation_note"])

    with st.expander("Derived features and model details"):
        st.dataframe(pd.DataFrame({"feature": list(res["derived_features"]),
                                   "value": [str(v) for v in res["derived_features"].values()]}), hide_index=True)
        st.json(res["scoring_model"])
    st.caption(res["decision_support_only"])