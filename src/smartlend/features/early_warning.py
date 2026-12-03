"""Module B feature engineering, time splitting with a label-window gap, and a leakage audit."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smartlend.config import PROJECT_ROOT


def load_ew_config(path: Path | None = None) -> dict:
    path = path or PROJECT_ROOT / "configs" / "early_warning.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _safe_ratio(num, den, fill: float) -> np.ndarray:
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    out = np.full(len(num), fill, dtype=float)
    np.divide(num, den, out=out, where=den > 0)
    return out


def add_ew_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise derivations (no statistics learned from data). No look-ahead: inputs are as-of-snapshot."""
    out = df.copy()
    for lag in (1, 2, 3):
        out[f"dpd_lag{lag}"] = out[f"dpd_lag{lag}"].fillna(0)        # no earlier snapshot = new loan, 0 DPD
    out["dpd_change_1m"] = out["dpd"] - out["dpd_lag1"]
    out["has_instalment_history"] = (out["n_due_all"] > 0).astype(int)
    out["late_share_6"] = _safe_ratio(out["late_6"], out["n_recent"], 0.0)
    out["avg_days_late_6"] = out["avg_days_late_6"].fillna(0.0)
    out["max_days_late_6"] = out["max_days_late_6"].fillna(0.0)
    out["ontime_ratio_all"] = _safe_ratio(out["n_ontime_all"], out["n_due_all"], 1.0)   # neutral until history exists
    out["remaining_instalments"] = (out["tenure_months"] - out["loan_age_months"]).clip(lower=0)
    out["outstanding_ratio"] = _safe_ratio(out["outstanding_principal"], out["principal_amount"], 1.0)
    out["vintage_year"] = out["disbursement_date"].dt.year
    return out


def ew_split(df: pd.DataFrame, time_col: str, s: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t = pd.to_datetime(df[time_col])
    train = df[t <= pd.Timestamp(s["train_end"])]
    valid = df[(t >= pd.Timestamp(s["valid_start"])) & (t <= pd.Timestamp(s["valid_end"]))]
    test = df[(t >= pd.Timestamp(s["test_start"])) & (t <= pd.Timestamp(s["test_end"]))]
    return train, valid, test


def audit_ew_split(train, valid, test, *, time_col: str, features: list[str], forbidden: list[str],
                   horizon_days: int) -> list[str]:
    """Return problems (empty = pass). Periods must be separated by at least the label horizon."""
    problems: list[str] = []
    parts = [("train", train), ("valid", valid), ("test", test)]
    for name, p in parts:
        if p.empty:
            problems.append(f"{name} split is empty")
    for (a, pa), (b, pb) in zip(parts, parts[1:]):
        if pa.empty or pb.empty:
            continue
        gap = (pb[time_col].min() - pa[time_col].max()).days
        if gap < horizon_days:
            problems.append(f"gap between {a} and {b} is {gap} days, below the {horizon_days}-day label horizon")
    bad = sorted(set(features) & set(forbidden))
    if bad:
        problems.append(f"forbidden columns used as features: {bad}")
    if len(features) != len(set(features)):
        problems.append("duplicate feature names")
    return problems