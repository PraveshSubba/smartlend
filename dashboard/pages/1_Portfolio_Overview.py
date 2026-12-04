import pandas as pd
import streamlit as st

from smartlend.dashboard_support.components import bar_fig, kpi_row, line_fig, scatter_fig, show
from smartlend.dashboard_support.fmt import fmt_cr, fmt_int
from smartlend.dashboard_support.theme import BAD, BLUE, TEAL, WARN
from smartlend.dashboard_support.ui import cached, page_header, sidebar_filters

page_header("Portfolio overview", ":material/monitoring:", "Book size, delinquency and performance by segment")
ids, cats = sidebar_filters()
dates = cached("list_snapshot_dates")
as_of = st.sidebar.selectbox("As-of month-end", dates, index=0, format_func=lambda d: d.isoformat())

k = cached("portfolio_kpis", as_of, ids, cats)
if not k["loans_disbursed"]:
    st.info("No loans match the selected filters.")
    st.stop()


def pct(v) -> str:
    return "n/a" if pd.isna(v) else f"{v:.2f}%"


kpi_row([
    {"label": "Loans disbursed", "value": fmt_int(k["loans_disbursed"]), "sub": "to date", "accent": TEAL},
    {"label": "Amount disbursed", "value": fmt_cr(k["disbursed"]), "sub": "to date", "accent": TEAL},
    {"label": "Active loans", "value": fmt_int(k["active_loans"]), "sub": f"as of {as_of.isoformat()}", "accent": BLUE},
    {"label": "Outstanding principal", "value": fmt_cr(k["outstanding"]), "sub": "active loans", "accent": BLUE}])
st.write("")
kpi_row([
    {"label": "PAR > 30 days", "value": pct(k["par30_pct"]), "sub": "share of outstanding", "accent": WARN},
    {"label": "PAR > 90 days", "value": pct(k["par90_pct"]), "sub": "share of outstanding", "accent": BAD},
    {"label": "Closed loans", "value": fmt_int(k["closed"]), "sub": "to date", "accent": TEAL},
    {"label": "Written-off loans", "value": fmt_int(k["written_off"]), "sub": "to date", "accent": BAD}])
st.caption("PAR = outstanding principal of active loans more than N days past due, divided by outstanding principal "
           "of active loans. Analytical measures only; not regulatory GNPA, NNPA or provisioning.")

tab_trend, tab_seg, tab_branch, tab_vintage = st.tabs(["Trend", "Vehicle categories", "Branches", "Vintages"])

with tab_trend:
    trend = cached("trend_monthly", ids, cats)
    show(line_fig(trend, "as_of_date", {"PAR > 30 days": "par30_pct", "PAR > 90 days": "par90_pct"},
                  "Portfolio at risk over time", suffix="%"))
    st.caption("The book is young in early 2021, so PAR is low by construction, not because of strong performance.")

with tab_seg:
    cat = cached("by_category", as_of, ids, cats)
    left, right = st.columns(2)
    with left:
        show(bar_fig(cat, "vehicle_category", "par30_pct", "PAR > 30 days by vehicle category", color=WARN,
                     suffix="%", horizontal=True))
    with right:
        show(bar_fig(cat, "vehicle_category", "outstanding_cr", "Outstanding principal (Rs crore)", color=BLUE,
                     horizontal=True))
    with st.expander("Table"):
        st.dataframe(cat[["vehicle_category", "active_loans", "outstanding_cr", "par30_pct", "par90_pct"]].round(2),
                     hide_index=True)

with tab_branch:
    br = cached("by_branch", as_of, ids, cats)
    show(scatter_fig(br, "outstanding_cr", "par30_pct", "active_loans", "region", "branch_name",
                     "Branches: outstanding (Rs crore) vs PAR > 30 days (bubble = active loans)"))
    st.caption("Small branches have noisy percentages; differences between branches are often within random variation.")
    st.dataframe(br[["branch_name", "region", "active_loans", "outstanding_cr", "par30_pct", "par90_pct"]],
                 hide_index=True,
                 column_config={"branch_name": "Branch", "region": "Region", "active_loans": "Active loans",
                                "outstanding_cr": st.column_config.NumberColumn("Outstanding (cr)", format="%.2f"),
                                "par30_pct": st.column_config.NumberColumn("PAR > 30 (%)", format="%.2f"),
                                "par90_pct": st.column_config.NumberColumn("PAR > 90 (%)", format="%.2f")})

with tab_vintage:
    v = cached("vintage_12m", ids, cats)
    if v.empty:
        st.info("No loans with a complete 12-month window match the filters.")
    else:
        v = v.assign(quarter=pd.to_datetime(v["vintage_qtr"]).dt.to_period("Q").astype(str))
        show(bar_fig(v, "quarter", "default_rate_pct", "12-month default rate by disbursement quarter", color=BAD,
                     suffix="%"))
        st.caption("Target: any month-end DPD > 90 within 12 months of disbursement (modelling target, not NPA).")