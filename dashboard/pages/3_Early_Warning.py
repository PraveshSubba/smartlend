import pandas as pd
import streamlit as st

from smartlend.dashboard_support.api_client import ApiError, ew_payload_from_row
from smartlend.dashboard_support.constants import TIER_ORDER
from smartlend.dashboard_support.fmt import fmt_int, fmt_pct
from smartlend.dashboard_support.ui import api_client, cached, page_header, sidebar_filters

page_header("Early warning and delinquency monitoring", "\U0001F6A8")
ids, cats = sidebar_filters()
months = cached("list_ew_months")
month = st.sidebar.selectbox("Snapshot month-end", months, index=0, format_func=lambda d: d.isoformat())
max_n = st.sidebar.number_input("Max accounts to score", 200, 25_000, 3_000, step=500,
                                help="Larger runs take longer. A random sample is used above this number.")

st.write("Scores every eligible account (active, 29 or fewer days past due) in the selected month and builds a "
         "collections worklist. Tiers use fixed score cut-offs from the validation data, so they mean the same "
         "thing whatever filters are applied.")

key = (month, ids, cats, int(max_n))
if st.button("Score this month", type="primary"):
    df = cached("ew_month", month, ids, cats)
    if df.empty:
        st.info("No eligible accounts match the filters.")
        st.stop()
    sampled = len(df) > max_n
    if sampled:
        df = df.sample(int(max_n), random_state=42).sort_values("loan_id")
    payloads = [ew_payload_from_row(r) for r in df.to_dict("records")]
    bar = st.progress(0.0, text="Scoring accounts via the API...")
    try:
        results = api_client().ew_batch(payloads, progress=lambda f: bar.progress(f, text="Scoring accounts via the API..."))
    except ApiError as exc:
        bar.empty()
        st.error(str(exc))
        st.stop()
    bar.empty()
    out = pd.DataFrame({
        "loan_id": df["loan_id"].to_numpy(), "tier": [r["tier"] for r in results],
        "risk_score": [r["delinquency_probability"] for r in results], "dpd": df["dpd"].to_numpy(),
        "branch": df["branch_name"].to_numpy(), "vehicle": df["vehicle_category"].to_numpy(),
        "recommended_action": [r["recommended_action"] for r in results],
        "human_review_field_visit": [r["human_review_field_visit"] for r in results],
        "indicators": ["; ".join(r["early_warning_indicators"]) for r in results],
        "outcome_30dpd_within_60d": df["reaches_30dpd_60d"].to_numpy()})
    warnings = sorted({w for r in results for w in r["warnings"]})
    st.session_state["ew_scored"] = {"key": key, "df": out, "sampled": sampled, "total": len(cached("ew_month", month, ids, cats)),
                                     "warnings": warnings}

state = st.session_state.get("ew_scored")
if not state or state["key"] != key:
    st.info("Choose a month and filters, then press 'Score this month'.")
    st.stop()

out = state["df"]
if state["sampled"]:
    st.warning(f"Random sample of {fmt_int(len(out))} of {fmt_int(state['total'])} eligible accounts was scored.")
for w in state["warnings"][:5]:
    st.warning(w)

st.subheader("Tier summary")
cols = st.columns(4)
for col, tier in zip(cols, TIER_ORDER):
    n = int((out["tier"] == tier).sum())
    col.metric(tier.replace("_", " ").title() if tier != "none" else "No tier", fmt_int(n), fmt_pct(n / len(out)))
st.caption("Tier 1: priority outreach and payment-difficulty assessment. Tier 2: customer-service follow-up. "
           "Tier 3: automated reminder. The model recommends prioritisation only; escalation needs a human decision.")

st.subheader("Collections worklist")
pick = st.multiselect("Tiers to show", TIER_ORDER[:3], default=TIER_ORDER[:3])
show_outcome = st.checkbox("Show historical outcome (backtest only)", False,
                           help="This month is historical, so we already know who reached 30+ DPD. A live month would not have it.")
work = out[out["tier"].isin(pick)].sort_values("risk_score", ascending=False)
cols_show = ["loan_id", "tier", "risk_score", "dpd", "branch", "vehicle", "recommended_action",
             "human_review_field_visit", "indicators"] + (["outcome_30dpd_within_60d"] if show_outcome else [])
st.dataframe(work[cols_show].round(4), hide_index=True)
st.download_button("Download worklist (CSV)", work[cols_show].to_csv(index=False).encode("utf-8"),
                   file_name=f"ew_worklist_{month.isoformat()}.csv", mime="text/csv")
st.caption("Indicators are descriptive facts from the account history, not model explanations.")

if show_outcome:
    bt = (out.groupby("tier")["outcome_30dpd_within_60d"].agg(accounts="size", positives="sum", observed_rate="mean")
          .reindex(TIER_ORDER).dropna().reset_index())
    bt["observed_rate"] = bt["observed_rate"].map(fmt_pct)
    st.subheader("Backtest: what actually happened")
    st.dataframe(bt, hide_index=True)