from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["models/credit_logreg_candidate.joblib", "models/credit_logreg_calibrator.joblib",
            "reports/credit_calibration.json", "data/processed/credit_risk_train.parquet",
            "reports/ew_selection.json", "models/ew_champion_calibrator.joblib",
            "data/processed/ew_valid.parquet"]


@pytest.fixture(scope="session")
def client():
    missing = [p for p in REQUIRED if not (ROOT / p).exists()]
    if missing:
        pytest.skip(f"API artifacts missing: {missing}")
    from fastapi.testclient import TestClient

    from api.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture
def credit_payload():
    def make(**overrides):
        base = {"application_ref": "T-1", "age_at_application": 38, "employment_type": "transport_operator",
                "business_vintage_yrs": 6.0, "monthly_income": 60000, "bureau_score": 690,
                "active_loans_count": 1, "existing_monthly_obligations": 5000, "previous_defaults_count": 0,
                "previous_delinquency_count": 1, "vehicle_category": "light_commercial",
                "vehicle_value": 900000, "vehicle_age": 0, "principal_amount": 700000, "tenure_months": 48,
                "interest_rate_pct": 13.5}
        return {**base, **overrides}
    return make


@pytest.fixture
def ew_payload():
    def make(**overrides):
        base = {"loan_ref": "L-1", "disbursement_date": "2023-06-15", "dpd": 0, "dpd_lag1": 0, "dpd_lag2": 0,
                "dpd_lag3": 0, "max_dpd_3m": 0, "max_dpd_6m": 0, "months_in_arrears_6m": 0,
                "months_30plus_to_date": 0, "n_recent": 6, "late_6": 0, "avg_days_late_6": 0.0,
                "max_days_late_6": 0.0, "n_due_all": 12, "n_unpaid_overdue": 0, "n_ontime_all": 12,
                "loan_age_months": 12, "tenure_months": 48, "outstanding_principal": 520000,
                "principal_amount": 700000, "bureau_score": 700, "previous_delinquency_count": 0,
                "emi_to_income": 0.3, "vehicle_category": "light_commercial"}
        return {**base, **overrides}
    return make

@pytest.fixture(scope="session")
def db_engine():
    """Real PostgreSQL engine, or skip when the database is not reachable."""
    try:
        from sqlalchemy import text

        from smartlend.database.connection import get_engine
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return engine
    except Exception as exc:                      # connection refused, missing env vars, etc.
        pytest.skip(f"PostgreSQL not reachable: {type(exc).__name__}")


@pytest.fixture(scope="session")
def db_loaded(db_engine):
    """The lending schema holds the generated data, or skip."""
    from sqlalchemy import text
    with db_engine.connect() as conn:
        try:
            n = conn.execute(text("SELECT COUNT(*) FROM lending.loans")).scalar()
        except Exception:
            pytest.skip("lending.loans does not exist: run scripts/init_db.py and scripts/load_data.py")
    if not n:
        pytest.skip("lending.loans is empty: run scripts/load_data.py")
    return db_engine


def require_files(*paths):
    missing = [p for p in paths if not (ROOT / p).exists()]
    if missing:
        pytest.skip(f"artifacts missing: {missing}")

def pytest_collection_modifyitems(config, items):
    """Marker policy: every test is 'integration' (needs models/database) or 'unit' (everything else)."""
    for item in items:
        if item.path.name in {"test_api.py"} and item.get_closest_marker("integration") is None:
            item.add_marker(pytest.mark.integration)        # loads the real saved models
        if item.get_closest_marker("integration") is None:
            item.add_marker(pytest.mark.unit)