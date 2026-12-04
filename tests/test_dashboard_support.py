import json
import typing

import httpx
import numpy as np
import pandas as pd

from api.schemas.credit import EmploymentType, VehicleCategory
from api.schemas.early_warning import EwSnapshot
from smartlend.dashboard_support import constants as C
from smartlend.dashboard_support.api_client import ew_payload_from_row, format_validation_error
from smartlend.dashboard_support.fmt import fmt_cr, fmt_pct
from smartlend.dashboard_support.queries import _filters


def _row():
    return {"loan_id": np.int64(32080), "disbursement_date": pd.Timestamp("2023-06-15"), "dpd": np.int64(22),
            "dpd_lag1": np.nan, "dpd_lag2": np.nan, "dpd_lag3": np.nan, "max_dpd_3m": np.int64(22),
            "max_dpd_6m": np.int64(22), "months_in_arrears_6m": np.int64(1), "months_30plus_to_date": np.int64(0),
            "n_recent": np.int64(6), "late_6": np.int64(2), "avg_days_late_6": np.float64(8.5),
            "max_days_late_6": np.nan, "n_due_all": np.int64(18), "n_unpaid_overdue": np.int64(1),
            "n_ontime_all": np.int64(14), "loan_age_months": np.int64(18), "tenure_months": np.int64(48),
            "outstanding_principal": np.float64(520000.0), "principal_amount": np.float64(700000.0),
            "bureau_score": np.nan, "previous_delinquency_count": np.int64(1), "emi_to_income": np.float64(0.34),
            "vehicle_category": "light_commercial"}


def test_ew_payload_matches_api_schema_and_validates():
    p = ew_payload_from_row(_row())
    assert set(p) == set(EwSnapshot.model_fields)
    json.dumps(p)                                           # must be JSON-serialisable
    snap = EwSnapshot(**p)
    assert snap.loan_ref == "32080" and snap.bureau_score is None and snap.dpd_lag1 is None
    assert isinstance(p["dpd"], int) and isinstance(p["outstanding_principal"], float)
    assert p["disbursement_date"] == "2023-06-15"


def test_dashboard_constants_match_api_literals():
    assert set(typing.get_args(EmploymentType)) == set(C.EMPLOYMENT_TYPES)
    assert set(typing.get_args(VehicleCategory)) == set(C.VEHICLE_CATEGORIES)


def test_validation_error_is_readable():
    r = httpx.Response(422, json={"detail": [{"loc": ["body", "bureau_score"], "msg": "Input should be <= 900"}]})
    msg = format_validation_error(r)
    assert "bureau_score" in msg and "900" in msg


def test_query_filters():
    clause, params = _filters((1, 2), ("bus",))
    assert "ANY(:branch_ids)" in clause and "ANY(:categories)" in clause
    assert params == {"branch_ids": [1, 2], "categories": ["bus"]}
    assert _filters((), ()) == ("", {})


def test_formatting():
    assert fmt_pct(0.0004) == "<0.1%" and fmt_pct(0.1234) == "12.3%" and fmt_pct(float("nan")) == "n/a"
    assert fmt_cr(25_000_000).endswith("2.50 cr")