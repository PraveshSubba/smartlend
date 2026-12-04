import pandas as pd
import streamlit as st

from smartlend.dashboard_support.fmt import fmt_cr, fmt_int
from smartlend.dashboard_support.ui import cached, page_header, sidebar_filters

page_header("Portfolio overview", "\U0001F4CA")
ids, cats = sidebar_filters()

dates = cached("list_snapshot_dates")
as_of = st.sidebar.selectbox("As-of month-end", dates, index=0, format_func=lambda d: d.isoformat())

k = cached("portfolio_kpis", as_of, ids, cats)
if not k["loans_disbursed"]:
    st.info("No loans match the selected filters.")
    st.stop()

c = st.columns(4)
c[0].metric("Loans disbursed (to date)", fmt_int(k["loans_disbursed"]))
c[1].metric("Amount disbursed", fmt_cr(k["disbursed"]))
c[2].metric("Active loans", fmt_int(k["active_loans"]))
c[3].metric("Outstanding principal (active)", fmt_cr(k["outstanding"]))
c = st.columns(4)
c[0].metric("PAR > 30 days", "n/a" if pd.isna(k["par30_pct"]) else f"{k['par30_pct']:.2f}%")
c[1].metric("PAR > 90 days", "n/a" if pd.isna(k["par90_pct"]) else f"{k['par90_pct']:.2f}%")
c[2].metric("Closed loans (to date)", fmt_int(k["closed"]))
c[3].metric("Written-off loans (to date)", fmt_int(k["written_off"]))
st.caption("PAR = outstanding principal of active loans more than N days past due, divided by outstanding principal "
           "of active loans. Analytical measures only; not regulatory GNPA, NNPA or provisioning.")

st.subheader("Delinquency trend")
trend = cached("trend_monthly", ids, cats).set_index("as_of_date")[["par30_pct", "par90_pct"]]
st.line_chart(trend)
st.caption("The book is young in early 2021, so PAR is low by construction rather than because of strong performance.")

left, right = st.columns(2)
with left:
    st.subheader("By vehicle category")
    cat = cached("by_category", as_of, ids, cats)[["vehicle_category", "active_loans", "outstanding_cr", "par30_pct", "par90_pct"]]
    st.dataframe(cat.round(2), hide_index=True)
with right:
    st.subheader("12-month default rate by disbursement quarter")
    v = cached("vintage_12m", ids, cats)
    if v.empty:
        st.info("No loans with a complete 12-month window match the filters.")
    else:
        st.bar_chart(v.set_index("vintage_qtr")["default_rate_pct"])
        st.caption("Target: any month-end DPD > 90 within 12 months of disbursement (modelling target, not NPA).")

st.subheader("By branch (sorted by outstanding)")
br = cached("by_branch", as_of, ids, cats)[["branch_name", "region", "active_loans", "outstanding_cr", "par30_pct", "par90_pct"]]
st.dataframe(br.round(2), hide_index=True)
st.caption("Small branches have noisy percentages; differences between branches are often within random variation.")