"""Database tests against the real PostgreSQL container. Skipped when it is not reachable."""
import pytest
from sqlalchemy import text

from tests.conftest import ROOT

pytestmark = pytest.mark.integration

EXPECTED_TABLES = {"branches", "customers", "vehicles", "loan_applications", "credit_assessments", "loans",
                   "repayment_schedules", "repayments", "loan_status_history", "risk_predictions"}


def test_schema_has_all_ten_tables(db_engine):
    with db_engine.connect() as conn:
        tables = set(conn.execute(text(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'lending'")).scalars())
    assert EXPECTED_TABLES <= tables


def test_eleven_foreign_keys(db_engine):
    with db_engine.connect() as conn:
        n = conn.execute(text("SELECT COUNT(*) FROM pg_constraint "
                              "WHERE contype = 'f' AND connamespace = 'lending'::regnamespace")).scalar()
    assert n == 11


def test_row_counts_match_design(db_loaded):
    with db_loaded.connect() as conn:
        apps = conn.execute(text("SELECT COUNT(*) FROM lending.loan_applications")).scalar()
        loans = conn.execute(text("SELECT COUNT(*) FROM lending.loans")).scalar()
        approved = conn.execute(text(
            "SELECT COUNT(*) FROM lending.loan_applications WHERE decision = 'approved'")).scalar()
    assert apps == 50_000
    assert loans == approved                       # every approved application has exactly one loan
    assert 34_000 <= loans <= 36_000               # about 70% approval by calibration


def test_constraints_reject_bad_data(db_loaded):
    """Constraints are real: an invalid insert must fail (and is rolled back, so the data stays clean)."""
    with pytest.raises(Exception):
        with db_loaded.begin() as conn:
            conn.execute(text("INSERT INTO lending.branches (branch_code, branch_name, city, state, region, opened_date) "
                              "VALUES ('X1', 'x', 'x', 'x', 'Atlantis', DATE '2000-01-01')"))


def test_data_quality_sql_reports_zero_violations(db_loaded):
    """Runs sql/04_data_quality.sql; the first result set holds one row per check with a violations count."""
    sql = (ROOT / "sql" / "04_data_quality.sql").read_text(encoding="utf-8")
    first_query = sql.split(";")[0]
    with db_loaded.connect() as conn:
        rows = conn.execute(text(first_query)).fetchall()
    assert len(rows) >= 10
    informational = {"duplicate customers (same dob, state, income)"}      # coincidence by rounding, not an error
    bad = {name: n for name, n in rows if n and name not in informational}
    assert not bad, f"data-quality violations: {bad}"


def test_label_view_rate_matches_generator_target(db_loaded):
    with db_loaded.connect() as conn:
        rate = conn.execute(text("SELECT AVG(defaulted_12m::int) FROM lending.v_loan_12m_label")).scalar()
    assert 0.06 <= float(rate) <= 0.08               # calibrated to 7%


def test_no_post_cutoff_or_future_information(db_loaded):
    with db_loaded.connect() as conn:
        n = conn.execute(text(
            "SELECT COUNT(*) FROM lending.repayments "
            "WHERE payment_date > (SELECT MAX(as_of_date) FROM lending.loan_status_history)")).scalar()
    assert n == 0