"""Phase 8: build leakage-audited train/valid/test datasets for Module A.

Usage (project root):  python scripts/build_credit_dataset.py
Outputs: data/processed/credit_risk_{train,valid,test}.parquet (raw engineered features; the fitted
preprocessing pipeline is built inside each model pipeline in Phase 9+).
"""
from __future__ import annotations

import logging

import pandas as pd

from smartlend.config import PROJECT_ROOT
from smartlend.database.queries import load_credit_risk_base
from smartlend.features.credit_risk import (
    add_derived_features, build_preprocessor, enabled_features, load_feature_config,
)
from smartlend.features.leakage import audit_split
from smartlend.features.splits import time_split

log = logging.getLogger("build_credit_dataset")
OUT = PROJECT_ROOT / "data" / "processed"


def describe(name: str, d: pd.DataFrame, target: str, time_col: str) -> None:
    log.info("%-5s n=%6d  defaults=%5d  rate=%5.2f%%  %s -> %s", name, len(d), int(d[target].sum()),
             100 * d[target].mean(), d[time_col].min().date(), d[time_col].max().date())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_feature_config()
    target, time_col = cfg["target"], cfg["time_column"]
    id_col = cfg["id_columns"][0]

    df = add_derived_features(load_credit_risk_base())
    s = cfg["split"]
    train, valid, test = time_split(df, time_col, s["train_end"], s["valid_end"], s["purge_months"])
    numeric, categorical = enabled_features(cfg)
    features = numeric + categorical

    log.info("features (%d): %s", len(features), features)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        describe(name, part, target, time_col)

    problems = audit_split(train, valid, test, id_col=id_col, time_col=time_col,
                           features=features, forbidden=list(cfg["excluded"]))
    if problems:
        for p in problems:
            log.error("LEAKAGE AUDIT FAILED: %s", p)
        raise SystemExit(1)
    log.info("leakage audit passed")

    missing = train[features].isna().mean()
    log.info("train missingness (%% of rows):\n%s", (100 * missing[missing > 0]).round(2).to_string())
    pre = build_preprocessor(numeric, categorical, scale=False).fit(train[features])
    x_train = pre.transform(train[features])
    x_valid, x_test = pre.transform(valid[features]), pre.transform(test[features])
    log.info("preprocessed shapes: train %s, valid %s, test %s", x_train.shape, x_valid.shape, x_test.shape)
    log.info("output columns: %s", list(x_train.columns))
    assert not x_train.isna().any().any() and not x_valid.isna().any().any() and not x_test.isna().any().any()

    OUT.mkdir(parents=True, exist_ok=True)
    all_cols = [c for g in cfg["feature_groups"].values() for c in g["numeric"] + g["categorical"]]
    keep = cfg["id_columns"] + [time_col, target] + list(dict.fromkeys(all_cols))
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        part[keep].to_parquet(OUT / f"credit_risk_{name}.parquet", index=False)
    log.info("saved datasets to %s", OUT)


if __name__ == "__main__":
    main()