from __future__ import annotations

import argparse
import logging
from pathlib import Path

from sqlalchemy import text

from smartlend.config import PROJECT_ROOT
from smartlend.database.connection import get_engine

log = logging.getLogger("init_db")
SQL_DIR: Path = PROJECT_ROOT / "sql"


def run_sql_file(engine, path: Path) -> None:
    """Execute a multi-statement SQL file in one transaction."""
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            cur.execute(path.read_text(encoding="utf-8"))
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()
    log.info("applied %s", path.name)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="drop the lending schema first")
    args = parser.parse_args()

    engine = get_engine()
    files = (["00_reset.sql"] if args.reset else []) + ["01_schema.sql", "03_views.sql", "06_credit_risk_base.sql"]
    for name in files:
        run_sql_file(engine, SQL_DIR / name)

    with engine.connect() as conn:
        tables = conn.execute(text(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'lending' ORDER BY 1"
        )).scalars().all()
    log.info("tables (%d): %s", len(tables), ", ".join(tables))


if __name__ == "__main__":
    main()