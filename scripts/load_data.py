"""Load data/synthetic/*.csv into PostgreSQL (truncates the lending tables first).

Usage (project root):  python scripts/load_data.py
"""
from __future__ import annotations

import logging

from smartlend.config import PROJECT_ROOT
from smartlend.database.connection import get_engine

log = logging.getLogger("load_data")
DATA = PROJECT_ROOT / "data" / "synthetic"

# (table, primary key) in foreign-key-safe load order
TABLES = [
    ("branches", "branch_id"), ("customers", "customer_id"), ("vehicles", "vehicle_id"),
    ("loan_applications", "application_id"), ("credit_assessments", "assessment_id"),
    ("loans", "loan_id"), ("repayment_schedules", "schedule_id"), ("repayments", "payment_id"),
    ("loan_status_history", "history_id"),
]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raw = get_engine().raw_connection()
    conn = raw.driver_connection
    try:
        with conn.cursor() as cur:
            all_tables = ["risk_predictions"] + [t for t, _ in reversed(TABLES)]
            cur.execute("TRUNCATE " + ", ".join(f"lending.{t}" for t in all_tables) + " RESTART IDENTITY CASCADE")
            for table, pk in TABLES:
                path = DATA / f"{table}.csv"
                with path.open("rb") as f:
                    cols = f.readline().decode().strip()
                with cur.copy(f"COPY lending.{table} ({cols}) FROM STDIN WITH (FORMAT csv, HEADER true)") as cp, \
                        path.open("rb") as f:
                    while chunk := f.read(1 << 20):
                        cp.write(chunk)
                cur.execute(f"SELECT setval(pg_get_serial_sequence('lending.{table}', '{pk}'), MAX({pk})) "
                            f"FROM lending.{table}")
                cur.execute(f"SELECT COUNT(*) FROM lending.{table}")
                log.info("loaded %-22s %9d rows", table, cur.fetchone()[0])
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        raw.close()


if __name__ == "__main__":
    main()