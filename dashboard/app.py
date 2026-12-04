
"""SmartLend dashboard home.
Run from the project root: streamlit run dashboard/app.py
"""
import streamlit as st

from smartlend.dashboard_support.api_client import ApiError
from smartlend.dashboard_support.components import kpi_row
from smartlend.dashboard_support.theme import BLUE, TEAL
from smartlend.dashboard_support.ui import api_client, page_header

# Add sufficient space below Streamlit's top navigation/header
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.5rem !important;
            padding-bottom: 2rem !important;
        }

        .sl-hero {
            margin-top: 1rem !important;
            margin-bottom: 1.5rem !important;
            padding: 2rem !important;
            overflow: visible !important;
            position: relative !important;
            z-index: 1;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

page_header("SmartLend", ":material/account_balance:", show_title=False)

st.markdown(
    """
    <div class="sl-hero">
        <h2>Decision support for credit review and collections</h2>
        <p>
            Two separate models for a vehicle lender: one scores applications
            by 12-month default risk, the other ranks active loans by the
            chance of slipping past 30 days within 60 days.
            Scores always come from the API, so there is a single source
            of risk logic.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

pages = [
    (
        "pages/1_Portfolio_Overview.py",
        "Portfolio overview",
        ":material/monitoring:",
        "Book size, outstanding principal, portfolio at risk, vintages and branches.",
    ),
    (
        "pages/2_Applicant_Risk.py",
        "Applicant risk",
        ":material/fact_check:",
        "Probability of default, risk band, reasons and the suggested review step.",
    ),
    (
        "pages/3_Early_Warning.py",
        "Early warning",
        ":material/notifications_active:",
        "Monthly collections worklist with tiers and recommended follow-up.",
    ),
    (
        "pages/4_Model_Performance.py",
        "Model performance",
        ":material/science:",
        "Sealed-test results, explainability, fairness checks and monitoring.",
    ),
]

for col, (path, label, icon, description) in zip(st.columns(4), pages):
    with col:
        with st.container(border=True):
            st.page_link(path, label=label, icon=icon)
            st.caption(description)

st.write("")

try:
    info = api_client().ready()

    kpi_row([
        {
            "label": "Credit model",
            "value": info["credit_model"],
            "sub": "API connected",
            "accent": TEAL,
        },
        {
            "label": "Early-warning model",
            "value": info["early_warning_model"],
            "sub": "API connected",
            "accent": BLUE,
        },
    ])

except ApiError as exc:
    st.error(str(exc))

st.caption(
    "Portfolio figures are analytical measures computed from the database, "
    "not regulatory GNPA / NNPA reporting."
)
