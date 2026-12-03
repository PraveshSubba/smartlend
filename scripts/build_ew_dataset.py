"""Phase 13a: build leakage-audited train/valid/test datasets for Module B.

Usage (project root):  python scripts/build_ew_dataset.py
"""
from __future__ import annotations

import logging

from smartlend.config import PROJECT_ROOT
from smartlend.database.queries import load_ew_snapshots
from smartlend.features.credit_risk import enabled_features
from smartlend.features.early_warning import add_ew_features, audit_ew_split, ew_split, load_ew_config

log = logging.getLogger("build_ew_dataset")
OUT = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_ew_config()
    target, time_col = cfg["target"], cfg["time_column"]
    df = add_ew_features(load_ew_snapshots())
    train, valid, test = ew_split(df, time_col, cfg["split"])
    numeric, categorical = enabled_features(cfg)
    features = numeric + categorical
    log.info("features (%d): %s", len(features), features)

    for name, p in (("train", train), ("valid", valid), ("test", test)):
        log.info("%-5s rows=%7d loans=%6d months=%2d positives=%6d rate=%.4f  %s -> %s", name, len(p),
                 p["loan_id"].nunique(), p[time_col].nunique(), int(p[target].sum()), p[target].mean(),
                 p[time_col].min().date(), p[time_col].max().date())

    problems = audit_ew_split(train, valid, test, time_col=time_col, features=features,
                              forbidden=list(cfg["excluded"]), horizon_days=cfg["label"]["horizon_days"])
    if problems:
        for p in problems:
            log.error("LEAKAGE AUDIT FAILED: %s", p)
        raise SystemExit(1)
    log.info("leakage audit passed")

    miss = train[features].isna().mean()
    log.info("train missingness (%% of rows):\n%s", (100 * miss[miss > 0]).round(2).to_string())
    log.info("train positive rate by current DPD bucket:\n%s",
             train.assign(b=train["dpd"].clip(upper=29).floordiv(10).astype(int)).groupby("b")[target]
             .agg(["size", "mean"]).round(4).to_string())

    all_cols = [c for g in cfg["feature_groups"].values() for c in g["numeric"] + g["categorical"]]
    keep = ["loan_id", time_col, target, "region", "employment_type", "vintage_year"] + list(dict.fromkeys(all_cols))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, p in (("train", train), ("valid", valid), ("test", test)):
        p[keep].to_parquet(OUT / f"ew_{name}.parquet", index=False)
    log.info("saved datasets to %s", OUT)


if __name__ == "__main__":
    main()