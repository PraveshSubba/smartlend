"""Probability calibration: Platt (sigmoid), isotonic, and calibration diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class IdentityCalibrator:
    def fit(self, p, y):
        return self

    def predict(self, p) -> np.ndarray:
        return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


class PlattCalibrator:
    """Sigmoid calibration: logistic regression of y on logit(raw score), effectively unpenalised."""

    def fit(self, p, y):
        self._lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p) -> np.ndarray:
        return self._lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


class IsotonicCalibrator:
    """Monotone step-function calibration. Flexible, but can overfit and creates tied scores."""

    def fit(self, p, y):
        self._iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip")
        self._iso.fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, p) -> np.ndarray:
        return self._iso.predict(np.asarray(p, dtype=float))


def make_calibrator(name: str):
    try:
        return {"none": IdentityCalibrator, "platt": PlattCalibrator, "isotonic": IsotonicCalibrator}[name]()
    except KeyError:
        raise ValueError(f"unknown calibrator: {name}") from None


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Regress y on logit(p). Ideal: slope 1 (spread right), intercept 0 (level right)."""
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(_logit(p).reshape(-1, 1), np.asarray(y))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def reliability_bins(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Equal-count bins by predicted probability: mean predicted vs observed rate."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(p, kind="mergesort")
    rows = [{"n": len(idx), "mean_predicted": float(p[idx].mean()), "observed_rate": float(y[idx].mean())}
            for idx in np.array_split(order, n_bins)]
    return pd.DataFrame(rows)


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """Count-weighted mean |observed - predicted| across equal-count bins."""
    t = reliability_bins(y, p, n_bins)
    return float((t["n"] / t["n"].sum() * (t["observed_rate"] - t["mean_predicted"]).abs()).sum())