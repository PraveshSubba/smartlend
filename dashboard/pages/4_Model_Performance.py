import pandas as pd
import streamlit as st

from smartlend.config import PROJECT_ROOT
from smartlend.dashboard_support.api_client import ApiError
from smartlend.dashboard_support.components import bar_fig, kpi_row, line_fig, show
from smartlend.dashboard_support.theme import BAD, BLUE, TEAL, WARN
from smartlend.dashboard_support.ui import api_client, page_header

page_header("Model performance", ":material/science:", "Sealed-test results, explainability and monitoring")
REPORTS, FIG = PROJECT_ROOT / "reports", PROJECT_ROOT / "reports" / "figures"


def table(path, title, index_col=None, digits=4):
    st.markdown(f"**{title}**")
    if path.exists():
        st.dataframe(pd.read_csv(path, index_col=index_col).round(digits))
    else:
        st.info(f"Not found: {path.name}")


def image(name, caption):
    if (FIG / name).exists():
        st.image(str(FIG / name), caption=caption)
    else:
        st.info(f"Not found: {name}")


def metric_cards(evaluation):
    if not evaluation:
        st.info("Evaluation summary not found.")
        return
    iv = evaluation["intervals"]
    kpi_row([{"label": "Test ROC-AUC", "value": f"{iv['roc_auc']['estimate']:.3f}",
              "sub": f"95% CI {iv['roc_auc']['ci_low']:.3f} to {iv['roc_auc']['ci_high']:.3f}", "accent": BLUE},
             {"label": "Test PR-AUC", "value": f"{iv['pr_auc']['estimate']:.3f}",
              "sub": f"95% CI {iv['pr_auc']['ci_low']:.3f} to {iv['pr_auc']['ci_high']:.3f}", "accent": TEAL}])


try:
    info = api_client().model_info()
except ApiError as exc:
    st.error(str(exc))
    st.stop()

tab_credit, tab_ew, tab_explain, tab_monitor = st.tabs(["Credit risk", "Early warning", "Explainability", "Monitoring"])

with tab_credit:
    c = info["credit_risk"]
    st.write(f"Model **{c['model_name']}** ({c['model_version']}), calibration: {c['calibration']}. Target: {c['target']}.")
    metric_cards(c["evaluation"])
    t = c["thresholds"]
    st.caption(f"Risk bands: medium from {t['medium']:.4f}, high from {t['high']:.4f} "
               f"(binding constraint: {t['high_binding_constraint']}). Test set evaluated once.")
    table(REPORTS / "credit_test_bands.csv", "Risk bands on the test set")
    table(REPORTS / "credit_test_metrics.csv", "Champion and challenger, raw and calibrated", index_col=0)
    image("credit_test_calibration.png", "Test-set reliability: predicted vs observed")

with tab_ew:
    e = info["early_warning"]
    st.write(f"Model **{e['model_name']}** ({e['model_version']}). Label: {e['label']}. Population: {e['population']}.")
    metric_cards(e["evaluation"])
    table(REPORTS / "ew_test_metrics.csv", "Champion vs simple DPD rules (test)", index_col=0)
    table(REPORTS / "ew_test_tiers.csv", "Collections tiers on the test set")
    table(REPORTS / "ew_test_segments.csv", "Segment performance (test, at least 20 positives)")

with tab_explain:
    st.write("Credit-risk reasons are exact SHAP contributions of the logistic model (log-odds relative to a reference applicant).")
    shap_path = REPORTS / "shap_global_logreg.csv"
    if shap_path.exists():
        g = pd.read_csv(shap_path, index_col=0).iloc[:, 0].sort_values(ascending=False).head(15).reset_index()
        g.columns = ["feature", "mean_abs_shap"]
        show(bar_fig(g, "feature", "mean_abs_shap", "Global importance: mean |SHAP|, top 15 (validation)",
                     color=BLUE, horizontal=True))
    image("shap_beeswarm.png", "SHAP beeswarm (validation)")
    table(REPORTS / "fairness_by_group_valid.csv", "Group-wise behaviour of the frozen policy (validation; wide intervals)", digits=3)
    st.caption("Excluding region and age removes the inputs, not necessarily a group-level effect. Intervals are wide.")

with tab_monitor:
    for mod, name in (("credit", "Credit risk"), ("ew", "Early warning")):
        st.markdown(f"### {name}")
        p = REPORTS / f"monitoring_{mod}_periods.csv"
        if not p.exists():
            st.info(f"Run: python scripts/run_monitoring.py --module {mod}")
            continue
        d = pd.read_csv(p)
        left, right = st.columns(2)
        with left:
            show(line_fig(d, "period", {"Champion": "auc", "Challenger": "challenger_auc"}, "AUC by period"))
        with right:
            show(line_fig(d, "period", {"Score PSI": "score_psi", "Max feature PSI": "max_feature_psi"},
                          "Drift (PSI)", hlines=[(0.10, WARN, "warn 0.10"), (0.25, BAD, "alert 0.25")]))
        st.dataframe(d[["period", "split", "n", "positives", "ratio", "auc", "score_psi", "max_feature_psi",
                        "top_feature", "status", "recommended_action"]].round(4), hide_index=True)

st.warning("Limitations: simulated data (effects are our assumptions); only approved loans are observed in training; "
           "cost and capacity figures are assumptions; segment samples are small. A model on simulated data "
           "demonstrates a pipeline, not real-world underwriting accuracy.")