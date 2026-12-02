"""Module A model constructors and data access."""
from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from smartlend.config import PROJECT_ROOT
from smartlend.features.credit_risk import build_preprocessor
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

PROCESSED = PROJECT_ROOT / "data" / "processed"


def load_split(name: str) -> pd.DataFrame:
    """name in {'train', 'valid', 'test'}."""
    return pd.read_parquet(PROCESSED / f"credit_risk_{name}.parquet")


def make_logreg(numeric: list[str], categorical: list[str], C: float = 1.0) -> Pipeline:
    """Impute -> scale -> one-hot -> L2 logistic regression. Preprocessing is fitted with the model."""
    pre = build_preprocessor(numeric, categorical, scale=True)
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=2000)   # lbfgs is deterministic
    return Pipeline([("prep", pre), ("clf", clf)])

def make_tree(numeric: list[str], categorical: list[str], max_depth: int = 5,
              min_samples_leaf: int = 50, seed: int = 42) -> Pipeline:
    pre = build_preprocessor(numeric, categorical, scale=False)
    clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=seed)
    return Pipeline([("prep", pre), ("clf", clf)])


def make_rf(numeric: list[str], categorical: list[str], n_estimators: int = 300,
            min_samples_leaf: int = 20, max_features="sqrt", seed: int = 42) -> Pipeline:
    pre = build_preprocessor(numeric, categorical, scale=False)
    clf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                 max_features=max_features, n_jobs=-1, random_state=seed)
    return Pipeline([("prep", pre), ("clf", clf)])


def make_xgb(numeric: list[str], categorical: list[str], n_estimators: int = 300,
             learning_rate: float = 0.05, max_depth: int = 3, min_child_weight: float = 5.0,
             subsample: float = 0.8, colsample_bytree: float = 0.8, reg_lambda: float = 1.0,
             seed: int = 42) -> Pipeline:
    """No scale_pos_weight on purpose: reweighting classes distorts probabilities, and we need calibrated PD."""
    pre = build_preprocessor(numeric, categorical, scale=False)
    clf = XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                        n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                        min_child_weight=min_child_weight, subsample=subsample,
                        colsample_bytree=colsample_bytree, reg_lambda=reg_lambda,
                        n_jobs=-1, random_state=seed)
    return Pipeline([("prep", pre), ("clf", clf)])