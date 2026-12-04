"""Portfolio queries for the dashboard (PostgreSQL). Analytical measures, NOT regulatory GNPA/NNPA reporting."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
from sqlalchemy import text

from smartlend.database.connection import get_engine


@lru_cache(maxsize=1)
def _engine():
    return get_engine()


def _read(sql: str, params: dict | None = None) -> pd.DataFrame:
    with _engine().connect() as conn:
        return pd.read_sql(text(sql), conn, params=params or {})


def _filters(branch_ids, categories) -> tuple[str, dict]:
    """Optional filters; expects tables aliased a (loan_applications) and v (vehicles)."""
    clause, params = "", {}
    if branch_ids:
        clause += " AND a.branch_id = ANY(:branch_ids)"
        params["branch_ids"] = list(branch_ids)
    if categories:
        clause += " AND v.vehicle_category = ANY(:categories)"
        params["categories"] = list(categories)
    return clause, params


_HIST = """
FROM lending.loan_status_history h
JOIN lending.loans l ON l.loan_id = h.loan_id
JOIN lending.loan_applications a ON a.application_id = l.application_id
JOIN lending.vehicles v ON v.vehicle_id = a.vehicle_id
JOIN lending.branches b ON b.branch_id = a.branch_id
"""

_PAR = """
COUNT(*) FILTER (WHERE h.loan_status = 'active') AS active_loans,
COALESCE(SUM(h.outstanding_principal) FILTER (WHERE h.loan_status = 'active'), 0)::float8 AS outstanding,
COALESCE(SUM(h.outstanding_principal) FILTER (WHERE h.loan_status = 'active' AND h.dpd > 30), 0)::float8 AS os_par30,
COALESCE(SUM(h.outstanding_principal) FILTER (WHERE h.loan_status = 'active' AND h.dpd > 90), 0)::float8 AS os_par90
"""


def _add_par(df: pd.DataFrame) -> pd.DataFrame:
    base = df["outstanding"].where(df["outstanding"] > 0)
    df["par30_pct"] = 100 * df["os_par30"] / base
    df["par90_pct"] = 100 * df["os_par90"] / base
    df["outstanding_cr"] = df["outstanding"] / 1e7
    return df


def list_branches() -> pd.DataFrame:
    return _read("SELECT branch_id, branch_name, region FROM lending.branches ORDER BY branch_name")


def list_snapshot_dates() -> list:
    s = _read("SELECT DISTINCT as_of_date FROM lending.loan_status_history ORDER BY 1 DESC")["as_of_date"]
    return list(s)


def list_ew_months() -> list:
    s = _read("SELECT DISTINCT as_of_date FROM lending.ew_snapshots ORDER BY 1 DESC")["as_of_date"]
    return list(s)


def portfolio_kpis(as_of, branch_ids=(), categories=()) -> dict:
    f, p = _filters(branch_ids, categories)
    snap = _read(f"SELECT {_PAR} {_HIST} WHERE h.as_of_date = :as_of {f}", {"as_of": as_of, **p}).iloc[0]
    cum = _read(f"""SELECT COUNT(*) FILTER (WHERE h.loan_status = 'written_off') AS written_off,
                           COUNT(*) FILTER (WHERE h.loan_status = 'closed') AS closed
                    {_HIST} WHERE h.as_of_date <= :as_of {f}""", {"as_of": as_of, **p}).iloc[0]
    dis = _read(f"""SELECT COUNT(*) AS loans, COALESCE(SUM(l.principal_amount), 0)::float8 AS disbursed
                    FROM lending.loans l
                    JOIN lending.loan_applications a ON a.application_id = l.application_id
                    JOIN lending.vehicles v ON v.vehicle_id = a.vehicle_id
                    WHERE l.disbursement_date <= :as_of {f}""", {"as_of": as_of, **p}).iloc[0]
    out = _add_par(pd.DataFrame([snap])).iloc[0].to_dict()
    out.update(written_off=int(cum["written_off"]), closed=int(cum["closed"]),
               loans_disbursed=int(dis["loans"]), disbursed=float(dis["disbursed"]))
    return out


def trend_monthly(branch_ids=(), categories=()) -> pd.DataFrame:
    f, p = _filters(branch_ids, categories)
    df = _read(f"SELECT h.as_of_date, {_PAR} {_HIST} WHERE TRUE {f} GROUP BY h.as_of_date ORDER BY 1", p)
    return _add_par(df)


def by_category(as_of, branch_ids=(), categories=()) -> pd.DataFrame:
    f, p = _filters(branch_ids, categories)
    df = _read(f"SELECT v.vehicle_category, {_PAR} {_HIST} WHERE h.as_of_date = :as_of {f} "
               "GROUP BY v.vehicle_category ORDER BY outstanding DESC", {"as_of": as_of, **p})
    return _add_par(df)


def by_branch(as_of, branch_ids=(), categories=()) -> pd.DataFrame:
    f, p = _filters(branch_ids, categories)
    df = _read(f"SELECT b.branch_name, b.region, {_PAR} {_HIST} WHERE h.as_of_date = :as_of {f} "
               "GROUP BY b.branch_name, b.region ORDER BY outstanding DESC", {"as_of": as_of, **p})
    return _add_par(df)


def vintage_12m(branch_ids=(), categories=()) -> pd.DataFrame:
    f, p = _filters(branch_ids, categories)
    df = _read(f"""SELECT DATE_TRUNC('quarter', vl.disbursement_date)::date AS vintage_qtr,
                          COUNT(*) AS loans, AVG(vl.defaulted_12m::int)::float8 AS default_rate
                   FROM lending.v_loan_12m_label vl
                   JOIN lending.loan_applications a ON a.application_id = vl.application_id
                   JOIN lending.vehicles v ON v.vehicle_id = a.vehicle_id
                   WHERE TRUE {f} GROUP BY 1 ORDER BY 1""", p)
    df["default_rate_pct"] = 100 * df["default_rate"]
    return df


def ew_month(month, branch_ids=(), categories=()) -> pd.DataFrame:
    f, p = _filters(branch_ids, categories)
    return _read(f"""SELECT s.*, br.branch_name
                     FROM lending.ew_snapshots s
                     JOIN lending.loans l ON l.loan_id = s.loan_id
                     JOIN lending.loan_applications a ON a.application_id = l.application_id
                     JOIN lending.vehicles v ON v.vehicle_id = a.vehicle_id
                     JOIN lending.branches br ON br.branch_id = a.branch_id
                     WHERE s.as_of_date = :month {f} ORDER BY s.loan_id""", {"month": month, **p})