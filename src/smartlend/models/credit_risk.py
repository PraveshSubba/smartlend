"""Module A model constructors and data access."""
from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from smartlend.config import PROJECT_ROOT
from smartlend.features.credit_risk import build_preprocessor

PROCESSED = PROJECT_ROOT / "data" / "processed"


def load_split(name: str) -> pd.DataFrame:
    """name in {'train', 'valid', 'test'}."""
    return pd.read_parquet(PROCESSED / f"credit_risk_{name}.parquet")


def make_logreg(numeric: list[str], categorical: list[str], C: float = 1.0) -> Pipeline:
    """Impute -> scale -> one-hot -> L2 logistic regression. Preprocessing is fitted with the model."""
    pre = build_preprocessor(numeric, categorical, scale=True)
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=2000)   # lbfgs is deterministic
    return Pipeline([("prep", pre), ("clf", clf)])