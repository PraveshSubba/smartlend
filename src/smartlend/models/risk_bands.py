"""Cost-based risk bands from calibrated PD. Thresholds come from a documented policy, not round numbers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smartlend.config import PROJECT_ROOT
from smartlend.eda.stats import wilson_ci

BAND_ORDER = ("low", "medium", "high")


def load_policy(path: Path | None = None) -> dict:
    path = path or PROJECT_ROOT / "configs" / "risk_policy.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def breakeven_pd(cost: float, effectiveness: float, lgd: float, ead: float) -> float:
    """PD above which an action's expected loss avoided exceeds its cost."""
    if min(cost, effectiveness, lgd, ead) <= 0:
        raise ValueError("cost, effectiveness, lgd and ead must be positive")
    return cost / (effectiveness * lgd * ead)


def thresholds_from_policy(policy: dict, ead: float) -> tuple[float, float]:
    t_med = breakeven_pd(policy["standard_verification"]["cost_inr"],
                         policy["standard_verification"]["effectiveness"], policy["lgd"], ead)
    t_high = breakeven_pd(policy["enhanced_review"]["cost_inr"],
                          policy["enhanced_review"]["effectiveness"], policy["lgd"], ead)
    if not 0 < t_med < t_high < 1:
        raise ValueError(f"invalid thresholds: medium={t_med:.4f}, high={t_high:.4f}")
    return t_med, t_high


def assign_bands(pd_hat, t_med: float, t_high: float) -> np.ndarray:
    p = np.asarray(pd_hat, dtype=float)
    return np.select([p >= t_high, p >= t_med], ["high", "medium"], default="low")


def band_table(y_true, pd_hat, bands) -> pd.DataFrame:
    y, p, b = np.asarray(y_true), np.asarray(pd_hat, dtype=float), np.asarray(bands)
    rows = []
    for name in BAND_ORDER:
        m = b == name
        n, d = int(m.sum()), int(y[m].sum())
        lo, hi = wilson_ci(d, n) if n else (np.nan, np.nan)
        rows.append({"band": name, "n": n, "share": n / len(y), "defaults": d,
                     "observed_rate": d / n if n else np.nan, "ci_low": lo, "ci_high": hi,
                     "mean_pd": float(p[m].mean()) if n else np.nan,
                     "share_of_all_defaults": d / y.sum() if y.sum() else np.nan})
    return pd.DataFrame(rows)


def capacity_threshold(pd_ref, max_share: float) -> float:
    """PD cut-off such that about `max_share` of the reference population scores at or above it."""
    if not 0 < max_share < 1:
        raise ValueError("max_share must be in (0, 1)")
    return float(np.quantile(np.asarray(pd_ref, dtype=float), 1 - max_share))


def final_thresholds(policy: dict, ead: float, pd_ref) -> dict:
    """Medium: cost break-even. High: the stricter of cost break-even and review capacity."""
    t_med, t_high_cost = thresholds_from_policy(policy, ead)
    t_cap = capacity_threshold(pd_ref, policy["review_capacity_share_max"])
    t_high = max(t_high_cost, t_cap)
    return {"t_medium": t_med, "t_high_cost": t_high_cost, "t_high_capacity": t_cap,
            "t_high": t_high, "binding": "capacity" if t_cap > t_high_cost else "cost"}