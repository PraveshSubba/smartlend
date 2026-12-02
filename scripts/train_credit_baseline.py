"""Phase 9: Logistic Regression baseline for Module A. Uses TRAIN and VALID only (test stays sealed).

Usage (project root):  python scripts/train_credit_baseline.py
"""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd

from smartlend.config import PROJECT_ROOT
from smartlend.evaluation.metrics import decile_table, evaluate_scores, threshold_report
from smartlend.features.credit_risk import enabled_features, load_feature_config
from smartlend.models.credit_risk import load_split, make_logreg

log = logging.getLogger("train_credit_baseline")
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
SELECTION_METRIC = "pr_auc"
SHOW = ["roc_auc", "gini", "pr_auc", "ks", "brier", "brier_skill", "log_loss",
        "recall_top_10pct", "precision_top_10pct", "lift_top_10pct"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_feature_config()
    numeric, categorical = enabled_features(cfg)
    features, target = numeric + categorical, cfg["target"]

    train, valid = load_split("train"), load_split("valid")        # test is NOT loaded
    x_tr, y_tr, x_va, y_va = train[features], train[target], valid[features], valid[target]
    log.info("train n=%d (rate %.4f) | valid n=%d (rate %.4f)", len(train), y_tr.mean(), len(valid), y_va.mean())

    # ---- benchmarks
    bench = {
        "constant_prevalence": evaluate_scores(y_va, np.full(len(y_va), y_tr.mean())),
        "bureau_score_only": evaluate_scores(
            y_va, -x_va["bureau_score"].fillna(x_tr["bureau_score"].median()).to_numpy() / 1000 + 1),
    }

    # ---- tune C on validation
    rows = []
    for c in C_GRID:
        m = make_logreg(numeric, categorical, C=c).fit(x_tr, y_tr)
        rows.append({"C": c, **evaluate_scores(y_va, m.predict_proba(x_va)[:, 1])})
    grid = pd.DataFrame(rows)
    log.info("validation results by C:\n%s", grid[["C"] + SHOW].round(4).to_string(index=False))
    best_c = float(grid.loc[grid[SELECTION_METRIC].idxmax(), "C"])
    log.info("selected C = %s (by validation %s)", best_c, SELECTION_METRIC)

    model = make_logreg(numeric, categorical, C=best_c).fit(x_tr, y_tr)
    p_va = model.predict_proba(x_va)[:, 1]
    final = evaluate_scores(y_va, p_va)

    comp = pd.DataFrame({k: {m: v[m] for m in SHOW} for k, v in bench.items()} | {"logreg": {m: final[m] for m in SHOW}})
    log.info("benchmarks vs model (validation):\n%s", comp.round(4).to_string())

    # ---- accuracy trap and capacity view
    t50 = threshold_report(y_va, p_va, 0.5)
    t_cap = threshold_report(y_va, p_va, float(np.quantile(p_va, 0.90)))
    log.info("threshold 0.5            : %s", {k: round(v, 4) for k, v in t50.items()})
    log.info("flag top 10 pct of scores: %s", {k: round(v, 4) for k, v in t_cap.items()})
    dec = decile_table(y_va, p_va)
    log.info("decile table (1 = riskiest):\n%s", dec.round(4).to_string(index=False))

    # ---- coefficients (standardised inputs: exp(coef) = odds ratio per 1 SD)
    names = model.named_steps["prep"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_[0]
    ctab = pd.DataFrame({"feature": names, "coef": coef, "odds_ratio": np.exp(coef)})
    ctab = ctab.reindex(ctab["coef"].abs().sort_values(ascending=False).index)
    log.info("top coefficients:\n%s", ctab.head(15).round(4).to_string(index=False))

    # ---- persist
    (PROJECT_ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, PROJECT_ROOT / "models" / "credit_logreg_baseline.joblib")
    (PROJECT_ROOT / "reports").mkdir(exist_ok=True)
    ctab.to_csv(PROJECT_ROOT / "reports" / "credit_baseline_coefficients.csv", index=False)
    (PROJECT_ROOT / "reports" / "credit_baseline_metrics.json").write_text(
        json.dumps({"selected_C": best_c, "validation": final, "benchmarks": bench}, indent=2), encoding="utf-8")
    log.info("saved model and metrics")


if __name__ == "__main__":
    main()