"""SHAP utilities: exact linear SHAP for the logistic champion, grouping back to original features,
and the per-applicant explanation payload for the API / dashboard.

Explanations are on the RAW model log-odds scale. The Module A calibrators were chosen as 'none', so
raw and calibrated PD are identical today. If a calibrator is added, show its PD next to this explanation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.pipeline import Pipeline

from smartlend.config import PROJECT_ROOT


@dataclass
class ShapResult:
    columns: list[str]          # transformed feature names
    values: np.ndarray          # (n, p) SHAP values, log-odds units
    base_value: float           # mean log-odds over the background data
    transformed: pd.DataFrame


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))

class LinearShapExplainer:
    """Exact linear SHAP with the background mean computed ONCE (cheap per-request explanations)."""

    def __init__(self, model: Pipeline, background: pd.DataFrame):
        self.prep, clf = model.named_steps["prep"], model.named_steps["clf"]
        xb = self.prep.transform(background)
        self.columns = list(xb.columns)
        self.coef = clf.coef_[0]
        self.mean_b = xb.to_numpy().mean(axis=0)
        self.base_value = float(clf.intercept_[0] + self.mean_b @ self.coef)

    def explain(self, X: pd.DataFrame) -> ShapResult:
        xt = self.prep.transform(X)
        values = (xt.to_numpy() - self.mean_b) * self.coef
        return ShapResult(list(xt.columns), values, self.base_value, xt)

def linear_shap(model: Pipeline, background: pd.DataFrame, X: pd.DataFrame) -> ShapResult:
    """Exact SHAP for a pipeline (prep -> LogisticRegression).

    For a linear model with independent features, the Shapley value of feature j is
        phi_j = coef_j * (x_j - mean_background_j)
    and the base value is intercept + sum_j coef_j * mean_background_j. The mean uses ALL background rows
    (the shap library subsamples the background to 100 rows by default, which we avoid).
    """
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    xb, xt = prep.transform(background), prep.transform(X)
    coef = clf.coef_[0]
    mean_b = xb.to_numpy().mean(axis=0)
    values = (xt.to_numpy() - mean_b) * coef
    base = float(clf.intercept_[0] + mean_b @ coef)
    return LinearShapExplainer(model, background).explain(X)

def original_feature(name: str, categorical: list[str]) -> str:
    """Map a transformed column back to its source feature (missing indicators and one-hot dummies)."""
    if name.startswith("missingindicator_"):
        return name[len("missingindicator_"):]
    for c in categorical:
        if name.startswith(c + "_"):
            return c
    return name


def group_shap(values: np.ndarray, columns: list[str], categorical: list[str]) -> pd.DataFrame:
    """Sum SHAP values of dummies / indicators into their original feature (per row)."""
    df = pd.DataFrame(values, columns=columns)
    mapping = {c: original_feature(c, categorical) for c in columns}
    return df.T.groupby(mapping).sum().T


def load_explanation_spec(path: Path | None = None) -> dict:
    path = path or PROJECT_ROOT / "configs" / "explanations.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["features"]


def format_value(value, fmt: str) -> str:
    if value is None or pd.isna(value):
        return "not available"
    if fmt == "int":
        return f"{int(round(float(value)))}"
    if fmt == "float1":
        return f"{float(value):.1f}"
    if fmt == "pct":
        return f"{100 * float(value):.0f}%"
    if fmt == "inr":
        return f"Rs {float(value):,.0f}"
    if fmt == "log_inr":
        return f"Rs {float(np.exp(float(value))):,.0f}"
    if fmt == "flag":
        return "Yes" if float(value) >= 0.5 else "No"
    return str(value).replace("_", " ")


def _py(value):
    if value is None or pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def explain_one(shap_row: pd.Series, raw_row: pd.Series, base_value: float, spec: dict, top_k: int = 5) -> dict:
    """Reason payload for one applicant. shap_row: SHAP grouped by original feature (log-odds)."""
    items = []
    for feat, sv in shap_row.items():
        s = spec.get(feat, {"label": feat, "fmt": "str"})
        v = raw_row.get(feat) if feat in raw_row.index else None
        items.append({"feature": feat, "label": s["label"], "value": _py(v),
                        "display_value": (s.get("missing", "not available") if (v is None or pd.isna(v))
                        else format_value(v, s["fmt"])),"shap_log_odds": float(sv)})
    logit = base_value + float(shap_row.sum())
    pos = sorted((i for i in items if i["shap_log_odds"] > 0), key=lambda i: -i["shap_log_odds"])[:top_k]
    neg = sorted((i for i in items if i["shap_log_odds"] < 0), key=lambda i: i["shap_log_odds"])[:top_k]
    return {"base_probability": sigmoid(base_value), "probability": sigmoid(logit), "log_odds": logit,
            "increases_risk": pos, "reduces_risk": neg}


def render_explanation(ex: dict) -> str:
    def pct(v: float) -> str:
        return "<0.1%" if v < 0.001 else f"{100 * v:.1f}%"

    lines = [f"PD {pct(ex['probability'])} (reference level {pct(ex['base_probability'])}: "
             "sigmoid of the average log-odds, not the portfolio default rate)"]
    for tag, key in (("+", "increases_risk"), ("-", "reduces_risk")):
        for it in ex[key]:
            lines.append(f"  {tag} {it['label']}: {it['display_value']}  ({it['shap_log_odds']:+.2f} log-odds)")
    return "\n".join(lines)