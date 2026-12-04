import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from smartlend.dashboard_support.api_client import ApiError, ew_payload_from_row
from smartlend.dashboard_support.components import kpi_row, show, style_fig, tier_fig
from smartlend.dashboard_support.constants import TIER_LABEL, TIER_ORDER
from smartlend.dashboard_support.fmt import fmt_int, fmt_pct
from smartlend.dashboard_support.theme import BAD, NAVY, TIER_COLOR
from smartlend.dashboard_support.ui import api_client, cached, page_header, sidebar_filters

page_header("Early warning", ":material/notifications_active:",
            "Monthly collections prioritisation (historical months are shown as a backtest)")
ids, cats = sidebar_filters()
months = cached("list_ew_months")
month = st.sidebar.selectbox("Snapshot month-end", months, index=0, format_func=lambda d: d.isoformat())
max_n = st.sidebar.number_input("Max accounts to score", min_value=200, max_value=25000, value=3000, step=500,
                                help="Larger runs take longer. A random sample is used above this number.")

st.write("Scores every eligible account (active, 29 or fewer days past due) in the selected month. Tiers use fixed "
         "score cut-offs from the validation data, so a tier means the same thing whatever filters are applied.")

key = (month, ids, cats, int(max_n))
if st.button("Score this month", type="primary"):
    df = cached("ew_month", month, ids, cats)
    total = len(df)
    if df.empty:
        st.info("No eligible accounts match the filters.")
        st.stop()
    sampled = total > max_n
    if sampled:
        df = df.sample(int(max_n), random_state=42).sort_values("loan_id")
    payloads = [ew_payload_from_row(r) for r in df.to_dict("records")]
    bar = st.progress(0.0, text="Scoring accounts via the API...")
    try:
        results = api_client().ew_batch(payloads,
                                        progress=lambda f: bar.progress(f, text="Scoring accounts via the API..."))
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
        "outcome": df["reaches_30dpd_60d"].to_numpy()})
    st.session_state["ew_scored"] = {"key": key, "df": out, "sampled": sampled, "total": total,
                                     "warnings": sorted({w for r in results for w in r["warnings"]})}

state = st.session_state.get("ew_scored")
if not state or state["key"] != key:
    st.info("Choose a month and filters, then press **Score this month**.")
    st.stop()

out = state["df"]
if state["sampled"]:
    st.warning(f"Random sample of {fmt_int(len(out))} of {fmt_int(state['total'])} eligible accounts was scored.")
for w in state["warnings"][:5]:
    st.warning(w)

kpi_row([{"label": TIER_LABEL[t], "value": fmt_int(int((out["tier"] == t).sum())),
          "sub": f"{fmt_pct((out['tier'] == t).mean())} of accounts", "accent": TIER_COLOR[t]} for t in TIER_ORDER])
st.write("")

tab_work, tab_tiers, tab_back = st.tabs(["Worklist", "Tier overview", "Backtest"])

with tab_work:
    pick = st.multiselect("Tiers to show", TIER_ORDER[:3], default=TIER_ORDER[:3], format_func=TIER_LABEL.get)
    work = out[out["tier"].isin(pick)].sort_values("risk_score", ascending=False)
    cols = ["loan_id", "tier", "risk_score", "dpd", "branch", "vehicle", "recommended_action",
            "human_review_field_visit", "indicators"]
    st.dataframe(work[cols], hide_index=True, column_config={
        "loan_id": "Loan", "tier": "Tier",
        "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0.0, max_value=1.0, format="%.3f"),
        "dpd": "DPD", "branch": "Branch", "vehicle": "Vehicle",
        "recommended_action": st.column_config.TextColumn("Recommended action", width="large"),
        "human_review_field_visit": st.column_config.CheckboxColumn("Field-visit review"),
        "indicators": st.column_config.TextColumn("Indicators", width="large")})
    st.download_button("Download worklist (CSV)", work[cols].to_csv(index=False).encode("utf-8"),
                       file_name=f"ew_worklist_{month.isoformat()}.csv", mime="text/csv")
    st.caption("Indicators are descriptive facts from the account history, not model explanations. "
               "Field-visit review is a flag for a human decision; the model never schedules one.")

with tab_tiers:
    counts = {t: int((out["tier"] == t).sum()) for t in TIER_ORDER}
    show(tier_fig(counts, TIER_LABEL, TIER_COLOR))
    st.markdown("**What each tier means**")
    st.markdown("- **Tier 1** (top 2% by score): priority outreach and payment-difficulty assessment.\n"
                "- **Tier 2** (next 3%): customer-service follow-up call.\n"
                "- **Tier 3** (next 5%): automated reminder before the next due date.\n\n"
                "The model recommends prioritisation only. Escalation requires a human decision.")

with tab_back:
    st.write("This month is historical, so we already know who reached 30+ DPD within 60 days. A live month would "
             "not have this column.")
    bt = (out.groupby("tier")["outcome"].agg(accounts="size", positives="sum", rate="mean")
          .reindex(TIER_ORDER).dropna().reset_index())
    base = float(out["outcome"].mean())
    fig = go.Figure(go.Bar(x=[TIER_LABEL[t] for t in bt["tier"]], y=100 * bt["rate"],
                           marker_color=[TIER_COLOR[t] for t in bt["tier"]],
                           text=[f"{100 * r:.1f}%" for r in bt["rate"]], textposition="outside", cliponaxis=False))
    fig.add_hline(y=100 * base, line_dash="dash", line_color=NAVY,
                  annotation_text=f"all accounts {100 * base:.1f}%", annotation_position="top left")
    fig.update_layout(title="Observed rate of reaching 30+ DPD within 60 days, by tier", yaxis_ticksuffix="%")
    show(style_fig(fig, legend=False))
    st.dataframe(bt.assign(tier=bt["tier"].map(TIER_LABEL), rate=bt["rate"].map(fmt_pct)), hide_index=True)