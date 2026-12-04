"""SmartLend dashboard home.  Run from the project root:  streamlit run dashboard/app.py"""
import streamlit as st

from smartlend.dashboard_support.api_client import ApiError
from smartlend.dashboard_support.ui import api_client, page_header

page_header("SmartLend", "\U0001F3E6")
st.subheader("Vehicle loan credit risk and early warning (simulated NBFC data)")

st.markdown("""
**Pages (left sidebar)**
1. **Portfolio overview**: book size, outstanding, delinquency (PAR), vintage and branch performance.
2. **Applicant risk assessment**: enter an application, get a probability of default, risk band, reasons and next step.
3. **Early warning**: score a monthly portfolio snapshot and get a prioritised collections worklist.
4. **Model performance**: test results, calibration, explainability, monitoring.

Scores always come from the API, so there is one source of risk logic. Portfolio figures are analytical measures
computed from the database and are not regulatory GNPA / NNPA reporting.
""")

try:
    info = api_client().ready()
    st.success(f"API connected. Credit model: {info['credit_model']} | Early-warning model: {info['early_warning_model']}")
except ApiError as exc:
    st.error(str(exc))