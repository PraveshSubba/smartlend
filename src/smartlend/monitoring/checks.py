"""Period-level monitoring checks: calibration, ranking, alert roll-up and persistence rules."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from smartlend.eda.stats import wilson_ci

SEVERITY = {"green": 0, "amber": 1, "red": 2}


def calibration_check(y, p, ratio_band=(0.85, 1.15), alpha: float = 0.05) -> dict:
    """Flag only if the gap is BOTH statistically significant (mean prediction outside the Wilson interval of
    the observed rate) AND practically significant (observed/predicted outside the ratio band)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    n, d = len(y), int(y.sum())
    observed, predicted = d / n, float(p.mean())
    lo, hi = wilson_ci(d, n, alpha)
    ratio = observed / predicted if predicted > 0 else float("nan")
    statistically = not (lo <= predicted <= hi)
    practically = bool(ratio < ratio_band[0] or ratio > ratio_band[1])
    return {"observed": observed, "mean_pred": predicted, "ratio": ratio, "ci_low": lo, "ci_high": hi,
            "flag": bool(statistically and practically)}


def auc_check(y, score, ref_auc: float, max_drop: float, min_positives: int) -> dict:
    y = np.asarray(y)
    if y.sum() < min_positives or y.sum() == len(y):
        return {"auc": float("nan"), "drop": float("nan"), "flag": False, "enough_data": False}
    auc = float(roc_auc_score(y, score))
    return {"auc": auc, "drop": ref_auc - auc, "flag": bool(ref_auc - auc > max_drop), "enough_data": True}


def overall_status(statuses) -> str:
    worst = max((SEVERITY[s] for s in statuses if s in SEVERITY), default=0)
    return {v: k for k, v in SEVERITY.items()}[worst]


def consecutive(flags, k: int) -> list[bool]:
    """True at position i once the flag has been True for the last k periods in a row."""
    out, run = [], 0
    for f in flags:
        run = run + 1 if f else 0
        out.append(run >= k)
    return out