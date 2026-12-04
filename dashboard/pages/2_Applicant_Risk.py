import json

import streamlit as st

from smartlend.dashboard_support.api_client import ApiError
from smartlend.dashboard_support.components import kpi_row, pd_gauge, reasons_chart, risk_banner, show
from smartlend.dashboard_support.constants import EMPLOYMENT_TYPES, RUPEE, VEHICLE_CATEGORIES
from smartlend.dashboard_support.fmt import fmt_pct
from smartlend.dashboard_support.presets import PRESETS, api_from_state, state_from_api
from smartlend.dashboard_support.theme import BLUE, TEAL
from smartlend.dashboard_support.ui import api_client, page_header

page_header("Applicant risk assessment", ":material/fact_check:",
            "Enter an application. The score, band, reasons and next step come from the API.")

if "f_age" not in st.session_state:
    st.session_state.update(state_from_api(PRESETS["Typical transport operator"]))


def _load_preset() -> None:
    name = st.session_state.get("f_preset")
    if name in PRESETS:
        st.session_state.update(state_from_api(PRESETS[name]))


left, right = st.columns([5, 7], gap="large")

with left:
    st.selectbox("Load an example applicant", ["Choose..."] + list(PRESETS), key="f_preset", on_change=_load_preset)

    with st.container(border=True):
        st.markdown("**Applicant**")
        st.text_input("Application reference", key="f_ref")
        a, b = st.columns(2)
        a.number_input("Age", min_value=18, max_value=100, step=1, key="f_age")
        b.selectbox("Employment type", EMPLOYMENT_TYPES, key="f_emp")
        st.checkbox("Monthly income documented", key="f_income_known")
        st.number_input(f"Monthly income ({RUPEE})", min_value=0.0, step=1000.0, key="f_income",
                        disabled=not st.session_state["f_income_known"])
        st.checkbox("Years in business known", key="f_vintage_known")
        st.number_input("Years in business", min_value=0.0, max_value=80.0, step=0.5, key="f_vintage",
                        disabled=not st.session_state["f_vintage_known"])

    with st.container(border=True):
        st.markdown("**Credit history**")
        st.checkbox("Bureau score available", key="f_bureau_known")
        st.slider("Bureau score", min_value=300, max_value=900, key="f_bureau",
                  disabled=not st.session_state["f_bureau_known"])
        a, b = st.columns(2)
        a.number_input("Active loans", min_value=0, max_value=50, step=1, key="f_active")
        b.number_input(f"Existing monthly obligations ({RUPEE})", min_value=0.0, step=500.0, key="f_obl")
        a, b = st.columns(2)
        a.number_input("Previous defaults", min_value=0, max_value=50, step=1, key="f_pdef")
        b.number_input("Previous delinquent episodes", min_value=0, max_value=200, step=1, key="f_pdel")

    with st.container(border=True):
        st.markdown("**Vehicle and loan**")
        a, b = st.columns(2)
        a.selectbox("Vehicle category", VEHICLE_CATEGORIES, key="f_cat")
        b.number_input("Vehicle age (years)", min_value=0, max_value=40, step=1, key="f_vage")
        a, b = st.columns(2)
        a.number_input(f"Vehicle value ({RUPEE})", min_value=1000.0, step=10000.0, key="f_vval")
        b.number_input(f"Loan amount ({RUPEE})", min_value=1000.0, step=10000.0, key="f_principal")
        a, b = st.columns(2)
        a.number_input("Tenure (months)", min_value=6, max_value=120, step=1, key="f_tenure")
        b.number_input("Quoted annual rate (%)", min_value=0.0, max_value=60.0, step=0.25, key="f_rate")

    run = st.button("Assess risk", type="primary")

with right:
    if run:
        payload = api_from_state(st.session_state)
        if payload["principal_amount"] > payload["vehicle_value"]:
            st.error("Loan amount cannot exceed vehicle value.")
        elif payload["monthly_income"] is not None and payload["monthly_income"] <= 0:
            st.error("Enter a monthly income above zero, or untick 'Monthly income documented'.")
        else:
            try:
                with st.spinner("Scoring..."):
                    st.session_state["credit_result"] = {"payload": payload,
                                                         "result": api_client().credit_predict(payload)}
            except ApiError as exc:
                st.session_state.pop("credit_result", None)
                st.error(str(exc))

    saved = st.session_state.get("credit_result")
    if not saved:
        st.info("Choose an example or fill in the form, then press **Assess risk**.")
    else:
        res = saved["result"]
        if saved["payload"] != api_from_state(st.session_state):
            st.warning("Inputs changed since this assessment. Press Assess risk to refresh.")
        band, t = res["risk_band"], res["thresholds"]
        risk_banner(band, f"Risk band: {band.upper()}", res["suggested_next_step"])

        g, m = st.columns([3, 2])
        with g:
            st.markdown("**Probability of default** (90+ DPD within 12 months)")
            show(pd_gauge(res["probability_of_default"], t["medium"], t["high"]))
        with m:
            kpi_row([{"label": "Probability of default", "value": fmt_pct(res["probability_of_default"]),
                      "sub": "calibrated", "accent": BLUE}])
            st.write("")
            kpi_row([{"label": "Reference level", "value": fmt_pct(res["reference_probability"]),
                      "sub": "the reasons are measured against this", "accent": TEAL}])
            st.caption(f"Band thresholds: medium from {fmt_pct(t['medium'])}, high from {fmt_pct(t['high'])}.")

        for w in res["warnings"]:
            st.warning(w)

        tab_why, tab_detail = st.tabs(["Why this score", "Details"])
        with tab_why:
            show(reasons_chart(res["increases_risk"], res["reduces_risk"]))
            st.caption(res["explanation_note"])
        with tab_detail:
            d = res["derived_features"]
            kpi_row([{"label": "EMI", "value": f"{RUPEE}{d['emi']:,.0f}", "sub": "monthly"},
                     {"label": "Loan to value", "value": fmt_pct(d["ltv"], 0)},
                     {"label": "EMI to income", "value": fmt_pct(d["emi_to_income"], 0)},
                     {"label": "Debt to income", "value": fmt_pct(d["dti"], 0)}])
            st.write("")
            st.json(res["scoring_model"])
            st.download_button("Download assessment (JSON)", json.dumps(res, indent=2).encode("utf-8"),
                               file_name=f"assessment_{res.get('application_ref') or 'application'}.json",
                               mime="application/json")
        st.caption(res["decision_support_only"])