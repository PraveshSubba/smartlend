"""Reusable read queries."""
from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine, text

from smartlend.database.connection import get_engine

NUMERIC_COLUMNS = [
    "age_at_application", "monthly_income", "business_vintage_yrs", "vehicle_value", "vehicle_age",
    "principal_amount", "down_payment", "tenure_months", "interest_rate_pct", "emi_amount", "ltv",
    "emi_to_income", "dti", "bureau_score", "active_loans_count", "existing_monthly_obligations",
    "previous_defaults_count", "previous_delinquency_count",
]


def load_credit_risk_base(engine: Engine | None = None) -> pd.DataFrame:
    """Labelled loans (full 12m window) with application-time features, ordered by disbursement date."""
    engine = engine or get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(
            "SELECT * FROM lending.v_credit_risk_base ORDER BY disbursement_date, loan_id"), conn)
    for c in NUMERIC_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["defaulted_12m"] = df["defaulted_12m"].astype(int)
    df["disbursement_date"] = pd.to_datetime(df["disbursement_date"])
    return df

def load_ew_snapshots(engine: Engine | None = None) -> pd.DataFrame:
    """Early-warning snapshot table, ordered by snapshot date."""
    engine = engine or get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text("SELECT * FROM lending.ew_snapshots ORDER BY as_of_date, loan_id"), conn)
    df["as_of_date"] = pd.to_datetime(df["as_of_date"])
    df["disbursement_date"] = pd.to_datetime(df["disbursement_date"])
    df["reaches_30dpd_60d"] = df["reaches_30dpd_60d"].astype(int)
    return df