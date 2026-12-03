"""Phase 13b: Module B model comparison with a pre-registered selection rule.

Fit on TRAIN, select on VALID (the TEST split is never loaded).
Rule: champion = logistic regression unless a challenger's loan-clustered bootstrap interval for
(PR-AUC difference vs logistic) lies entirely above zero.

Usage (project root):  python scripts/train_ew_models.py     (roughly 10-15 minutes)
"""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from smartlend.config import PROJECT_ROOT
from smartlend.evaluation.ew_metrics import cluster_bootstrap, summarise_scores
from smartlend.evaluation.metrics import evaluate_scores
from smartlend.features.credit_risk import enabled_features
from smartlend.features.early_warning import load_ew_config
from smartlend.models.calibration import calibration_slope_intercept, expected_calibration_error, make_calibrator
from smartlend.models.credit_risk import make_logreg, make_rf, make_xgb
from smartlend.models.early_warning import load_ew_split
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

log = logging.getLogger("train_ew_models")
MIN_LOGLOSS_GAIN = 0.0005
GRIDS = {
    "logreg": (make_logreg, [dict(C=c) for c in (0.001, 0.003, 0.01, 0.03)]),
    "random_forest": (make_rf, [dict(n_estimators=150, min_samples_leaf=l, max_features=f)
                                for l in (100, 400) for f in ("sqrt", 0.4)]),
    "xgboost": (make_xgb, [dict(max_depth=d, learning_rate=0.1, n_estimators=n)
                           for d in (3, 5) for n in (150, 300)]),
}


def main() -> None:
    (PROJECT_ROOT / "reports").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(PROJECT_ROOT / "reports" / "ew_models_log.txt", mode="w", encoding="utf-8")])
    cfg = load_ew_config()
    numeric, categorical = enabled_features(cfg)
    cols = numeric + categorical
    target, time_col, shares = cfg["target"], cfg["time_column"], cfg["capacity"]["review_shares"]
    train, valid = load_ew_split("train"), load_ew_split("valid")
    y, loans = valid[target].to_numpy(), valid["loan_id"].to_numpy()
    log.info("%d features | train %d rows | valid %d rows (%d positives)", len(cols), len(train), len(valid), y.sum())

    total_fits = sum(len(grid) for _, grid in GRIDS.values())
    results, preds, models, best_params = {}, {}, {}, {}
    with logging_redirect_tqdm(), tqdm(total=total_fits, desc="Training", unit="model",
                                       dynamic_ncols=True) as bar:
        for name, (maker, grid) in GRIDS.items():
            rows, best = [], None
            for params in grid:
                bar.set_postfix_str(f"{name} {params}"[:60])
                m = maker(numeric, categorical, **params).fit(train[cols], train[target])
                p = m.predict_proba(valid[cols])[:, 1]
                ev = evaluate_scores(y, p)
                rows.append({**params, "roc_auc": ev["roc_auc"], "pr_auc": ev["pr_auc"], "brier": ev["brier"]})
                if best is None or ev["pr_auc"] > best[0]:
                    best = (ev["pr_auc"], params, m, p)
                bar.update(1)
            log.info("%s grid (validation):\n%s", name, pd.DataFrame(rows).round(4).to_string(index=False))
            _, best_params[name], models[name], preds[name] = best
            results[name] = summarise_scores(valid, preds[name], target, time_col, shares)
            log.info("%s selected: %s", name, best_params[name])

    jitter = np.random.default_rng(42).random(len(valid)) * 1e-3
    results["rule_current_dpd"] = summarise_scores(valid, valid["dpd"].to_numpy() + jitter, target, time_col, shares)
    log.info("validation comparison:\n%s", pd.DataFrame(results).round(4).to_string())

    boots = {n: {m: cluster_bootstrap(y, preds[n], loans, score_b=preds["logreg"], metric=m, n_boot=150)
                 for m in ("pr_auc", "roc_auc")} for n in ("random_forest", "xgboost")}
    rows = [{"model_vs_logreg": n, "metric": m, **{k: round(v, 4) for k, v in r.items()}}
            for n, d in boots.items() for m, r in d.items()]
    log.info("loan-clustered bootstrap, 95%% interval of (model - logreg):\n%s", pd.DataFrame(rows).to_string(index=False))
    eligible = [n for n in boots if boots[n]["pr_auc"]["ci_low"] > 0]
    champion = max(eligible, key=lambda n: results[n]["pr_auc"]) if eligible else "logreg"
    log.info("CHAMPION = %s (challengers with PR-AUC interval above 0: %s)", champion, eligible or "none")

    raw = preds[champion]
    crow = []
    for method in ("none", "platt", "isotonic"):
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(raw, y, groups=loans):
            oof[te] = make_calibrator(method).fit(raw[tr], y[tr]).predict(raw[te])
        slope, _ = calibration_slope_intercept(y, oof)
        crow.append({"method": method, "log_loss": log_loss(y, oof), "ece": expected_calibration_error(y, oof),
                     "cal_slope": slope, "mean_pred": oof.mean()})
    ctab = pd.DataFrame(crow)
    log.info("calibration of %s (validation, 5-fold grouped by loan):\n%s", champion, ctab.round(5).to_string(index=False))
    base_ll = float(ctab.loc[ctab["method"] == "none", "log_loss"].iloc[0])
    best_row = ctab.loc[ctab["log_loss"].idxmin()]
    method = str(best_row["method"]) if base_ll - float(best_row["log_loss"]) >= MIN_LOGLOSS_GAIN else "none"
    log.info("chosen calibrator: %s", method)

    xm = models["xgboost"]
    imp = pd.Series(xm.named_steps["clf"].feature_importances_,
                    index=xm.named_steps["prep"].get_feature_names_out()).sort_values(ascending=False)
    log.info("XGBoost gain importance (top 10):\n%s", imp.head(10).round(4).to_string())

    (PROJECT_ROOT / "models").mkdir(exist_ok=True)
    for n, m in models.items():
        joblib.dump(m, PROJECT_ROOT / "models" / f"ew_{n}_candidate.joblib")
    joblib.dump(make_calibrator(method).fit(raw, y), PROJECT_ROOT / "models" / "ew_champion_calibrator.joblib")
    pd.DataFrame(results).to_csv(PROJECT_ROOT / "reports" / "ew_model_comparison.csv")
    (PROJECT_ROOT / "reports" / "ew_selection.json").write_text(json.dumps(
        {"champion": champion, "calibrator": method, "best_params": best_params,
         "rule": "logreg unless challenger PR-AUC bootstrap interval (by loan) is entirely above 0"},
        indent=2), encoding="utf-8")
    log.info("saved candidates, calibrator and selection")


if __name__ == "__main__":
    main()