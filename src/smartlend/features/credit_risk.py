"""Module A feature engineering: deterministic derivations + a leakage-safe preprocessing pipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from smartlend.config import PROJECT_ROOT


def load_feature_config(path: Path | None = None) -> dict:
    path = path or PROJECT_ROOT / "configs" / "features.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def enabled_features(cfg: dict) -> tuple[list[str], list[str]]:
    """(numeric, categorical) columns from every enabled feature group, order preserved."""
    numeric: list[str] = []
    categorical: list[str] = []
    for group in cfg["feature_groups"].values():
        if group.get("enabled"):
            numeric += group["numeric"]
            categorical += group["categorical"]
    return numeric, categorical


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise derivations only (no statistics learned from data), so safe before splitting.

    Missing values stay NaN here; imputation happens inside the pipeline, fitted on training data.
    """
    out = df.copy()
    out["log_monthly_income"] = np.log(out["monthly_income"])      # income > 0 by DB constraint
    out["log_principal"] = np.log(out["principal_amount"])
    out["log_vehicle_value"] = np.log(out["vehicle_value"])
    out["is_new_to_credit"] = out["bureau_score"].isna().astype(int)
    out["has_prior_default"] = (out["previous_defaults_count"] > 0).astype(int)
    out["has_prior_delinquency"] = (out["previous_delinquency_count"] > 0).astype(int)
    return out


def build_preprocessor(numeric: list[str], categorical: list[str], scale: bool = False) -> ColumnTransformer:
    """Median-impute (+ missing indicators), optional scaling, one-hot encode.

    scale=True for Logistic Regression; trees do not need it.
    Fit on TRAINING rows only. Validation/test rows are only transformed.
    """
    num_steps: list[tuple] = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                 sparse_output=False)),
    ]
    pre = ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", Pipeline(cat_steps), categorical)],
        remainder="drop", verbose_feature_names_out=False,
    )
    pre.set_output(transform="pandas")
    return pre