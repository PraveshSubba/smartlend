import pandas as pd
import streamlit as st

from smartlend.config import PROJECT_ROOT
from smartlend.dashboard_support.api_client import ApiError
from smartlend.dashboard_support.ui import api_client, page_header

page_header("Model performance and explainability", "\U0001F9EA")
REPORTS, FIG = PROJECT_ROOT / "reports", PROJECT_ROOT / "reports" / "figures"


def table(path, title, index_col=None, round_to=4):
    st.markdown(f"**{title}**")
    if path.exists():
        st.dataframe(pd.read_csv(path, index_col=index_col).round(round_to))
    else:
        st.info(f"Not found: {path.name}")


def image(name, caption):
    if (FIG / name).exists():
        st.image(str(FIG / name), caption=caption)
    else:
        st.info(f"Not found: {name}")


def intervals(ev):
    if not ev:
        return pd.DataFrame()
    return pd.DataFrame(ev["intervals"]).T.round(4)


try:
    info = api_client().model_info()
except ApiError as exc:
    st.error(str(exc))
    st.stop()

tab_credit, tab_ew, tab_explain, tab_monitor = st.tabs(["Credit risk", "Early warning", "Explainability", "Monitoring"])

with tab_credit:
    c = info["credit_risk"]
    st.write(f"Model: **{c['model_name']}** ({c['model_version']}), calibration: {c['calibration']}. Target: {c['target']}.")
    t = c["thresholds"]
    st.write(f"Risk bands: medium from {t['medium']:.4f}, high from {t['high']:.4f} (binding constraint: {t['high_binding_constraint']}).")
    st.markdown("**Test-set metrics with 95% bootstrap intervals** (evaluated once)")
    st.dataframe(intervals(c["evaluation"]))
    table(REPORTS / "credit_test_metrics.csv", "Test metrics: champion and challenger, raw and calibrated", index_col=0)
    table(REPORTS / "credit_test_bands.csv", "Risk bands on the test set")
    image("credit_test_calibration.png", "Test-set reliability: predicted vs observed")

with tab_ew:
    e = info["early_warning"]
    st.write(f"Model: **{e['model_name']}** ({e['model_version']}). Label: {e['label']}. Population: {e['population']}.")
    st.markdown("**Test-set metrics with 95% intervals (bootstrap by loan)**")
    st.dataframe(intervals(e["evaluation"]))
    table(REPORTS / "ew_test_metrics.csv", "Champion vs simple DPD rules (test)", index_col=0)
    table(REPORTS / "ew_test_tiers.csv", "Collections tiers on the test set")
    table(REPORTS / "ew_test_segments.csv", "Segment performance (test, at least 20 positives)")

with tab_explain:
    st.write("Credit-risk reasons are exact SHAP contributions of the logistic model (log-odds relative to a reference applicant).")
    shap_path = REPORTS / "shap_global_logreg.csv"
    if shap_path.exists():
        g = pd.read_csv(shap_path, index_col=0).iloc[:, 0].sort_values().tail(15)
        st.markdown("**Global importance: mean |SHAP|, top 15 (validation)**")
        st.bar_chart(g)
    image("shap_beeswarm.png", "SHAP beeswarm (validation)")
    table(REPORTS / "fairness_by_group_valid.csv", "Group-wise behaviour of the frozen policy (validation; wide intervals)", round_to=3)
    st.caption("Excluding region and age removes the inputs, not necessarily a group-level effect. Intervals are wide.")

with tab_monitor:
    for mod in ("credit", "ew"):
        p = REPORTS / f"monitoring_{mod}_periods.csv"
        st.markdown(f"**{'Credit risk' if mod == 'credit' else 'Early warning'}: period report**")
        if p.exists():
            d = pd.read_csv(p)
            st.dataframe(d[["period", "split", "n", "positives", "ratio", "auc", "score_psi", "max_feature_psi",
                            "top_feature", "status", "recommended_action"]].round(4), hide_index=True)
        else:
            st.info(f"Run: python scripts/run_monitoring.py --module {mod}")
        image(f"monitoring_{mod}.png", "PSI drift, calibration and AUC over time")

st.warning("Limitations: simulated data (effects are our assumptions); only approved loans are observed in training; "
           "cost and capacity figures are assumptions; segment samples are small. A model on simulated data demonstrates "
           "a pipeline, not real-world underwriting accuracy.")