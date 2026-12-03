"""Phase 13a: materialise lending.ew_snapshots from the SQL template.

Usage (project root):  python scripts/build_ew_snapshots.py      (takes a few minutes)
"""
from __future__ import annotations

import logging
import time

import pandas as pd
from sqlalchemy import text

from smartlend.config import PROJECT_ROOT
from smartlend.database.connection import get_engine
from smartlend.features.early_warning import load_ew_config

log = logging.getLogger("build_ew_snapshots")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    lab = load_ew_config()["label"]
    params = {"dpd_threshold": int(lab["dpd_threshold"]), "horizon_days": int(lab["horizon_days"]),
              "eligible_dpd_max": int(lab["eligible_dpd_max"])}
    sql = (PROJECT_ROOT / "sql" / "07_ew_snapshots.sql.tpl").read_text(encoding="utf-8").format(**params)

    engine = get_engine()
    t0 = time.time()
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            cur.execute(sql)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()
    log.info("built lending.ew_snapshots in %.0fs with %s", time.time() - t0, params)

    with engine.connect() as conn:
        tot = pd.read_sql(text("SELECT COUNT(*) AS n, AVG(reaches_30dpd_60d::int) AS rate, "
                               "MIN(as_of_date) AS first, MAX(as_of_date) AS last FROM lending.ew_snapshots"), conn)
        by_dpd = pd.read_sql(text(
            "SELECT CASE WHEN dpd = 0 THEN '0 (current)' ELSE '1-29 (already late)' END AS dpd_now, "
            "COUNT(*) AS n, SUM(reaches_30dpd_60d::int) AS positives, AVG(reaches_30dpd_60d::int) AS rate "
            "FROM lending.ew_snapshots GROUP BY 1 ORDER BY 1"), conn)
        by_year = pd.read_sql(text(
            "SELECT EXTRACT(YEAR FROM as_of_date)::int AS year, COUNT(*) AS n, "
            "AVG(reaches_30dpd_60d::int) AS rate FROM lending.ew_snapshots GROUP BY 1 ORDER BY 1"), conn)
        dup = pd.read_sql(text("SELECT COUNT(*) - COUNT(DISTINCT (loan_id, as_of_date)) AS dup_rows "
                               "FROM lending.ew_snapshots"), conn)
    log.info("overall:\n%s", tot.to_string(index=False))
    log.info("by current DPD (checks that current accounts can also be positive):\n%s", by_dpd.round(4).to_string(index=False))
    log.info("by calendar year:\n%s", by_year.round(4).to_string(index=False))
    log.info("duplicate (loan, month) rows: %d (must be 0)", int(dup["dup_rows"].iloc[0]))


if __name__ == "__main__":
    main()