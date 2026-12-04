"""HTTP client for the SmartLend API. The dashboard never scores anything itself."""
from __future__ import annotations

import os

import httpx
import pandas as pd
import yaml

from smartlend.config import PROJECT_ROOT
from smartlend.dashboard_support.constants import EW_API_FIELDS, EW_FLOAT_FIELDS, EW_INT_FIELDS


class ApiError(Exception):
    """Raised with a message that is safe to show to the user."""


def default_base_url() -> str:
    env = os.environ.get("SMARTLEND_API_URL")
    if env:
        return env.rstrip("/")
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "api.yaml").read_text(encoding="utf-8"))
    return f"http://{cfg['host']}:{cfg['port']}"


def format_validation_error(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        return response.text[:300]
    if isinstance(detail, str):
        return detail
    lines = []
    for item in detail or []:
        loc = ".".join(str(p) for p in item.get("loc", []) if p != "body")
        lines.append(f"- {loc}: {item.get('msg', 'invalid value')}")
    return "\n".join(lines) or "invalid input"


def _missing(v) -> bool:
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def ew_payload_from_row(row: dict) -> dict:
    """Convert one ew_snapshots row into the API request body (exactly the fields the API accepts)."""
    out = {"loan_ref": str(row["loan_id"]),
           "disbursement_date": pd.Timestamp(row["disbursement_date"]).strftime("%Y-%m-%d")}
    for f in EW_API_FIELDS:
        v = row.get(f)
        if _missing(v):
            out[f] = None
        elif f in EW_INT_FIELDS:
            out[f] = int(v)
        elif f in EW_FLOAT_FIELDS:
            out[f] = float(v)
        else:
            out[f] = str(v)
    return out


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 120.0):
        self.base_url = (base_url or default_base_url()).rstrip("/")
        self.timeout = timeout

    def _call(self, method: str, path: str, json: dict | None = None) -> dict:
        try:
            r = httpx.request(method, self.base_url + path, json=json, timeout=self.timeout)
        except httpx.ConnectError as exc:
            raise ApiError(f"Cannot reach the API at {self.base_url}. Start it with: python scripts/run_api.py") from exc
        except httpx.TimeoutException as exc:
            raise ApiError("The API took too long to respond.") from exc
        if r.status_code == 422:
            raise ApiError("The API rejected the input:\n" + format_validation_error(r))
        if r.status_code >= 400:
            raise ApiError(f"API error {r.status_code}: {format_validation_error(r)}")
        return r.json()

    def ready(self) -> dict:
        return self._call("GET", "/ready")

    def model_info(self) -> dict:
        return self._call("GET", "/model-info")

    def credit_predict(self, payload: dict) -> dict:
        return self._call("POST", "/credit-risk/predict", payload)

    def ew_batch(self, accounts: list[dict], tier_method: str = "reference_cutoffs",
                 chunk_size: int = 500, progress=None) -> list[dict]:
        results: list[dict] = []
        for i in range(0, len(accounts), chunk_size):
            chunk = accounts[i:i + chunk_size]
            resp = self._call("POST", "/early-warning/batch", {"accounts": chunk, "tier_method": tier_method})
            results.extend(resp["results"])
            if progress:
                progress(min(1.0, (i + len(chunk)) / len(accounts)))
        return results