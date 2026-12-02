"""Phase 10: Decision Tree / Random Forest / XGBoost vs Logistic baseline, plus feature-group ablation.
Fit on TRAIN, select on VALID. The test split is never loaded.

Usage (project root):  python scripts/train_credit_models.py
"""
from __future__ import annotations

import json
import logging

import joblib
import pandas as pd

from smartlend.config import PROJECT_ROOT
from smartlend.evaluation.metrics import evaluate_scores, paired_bootstrap_diff
from smartlend.features.credit_risk import enabled_features, load_feature_config
from smartlend.models.credit_risk import load_split, make_logreg, make_rf, make_tree, make_xgb

log = logging.getLogger("train_credit_models")
SELECT = "pr_auc"
SHOW = ["roc_auc", "pr_auc", "ks", "brier", "log_loss", "recall_top_10pct", "lift_top_10pct"]

GRIDS = {
    "decision_tree": (make_tree, [dict(max_depth=d, min_samples_leaf=l)
                                  for d in (3, 4, 5, 6) for l in (30, 100)]),
    "random_forest": (make_rf, [dict(min_samples_leaf=l, max_features=f)
                                for l in (10, 30, 60) for f in ("sqrt", 0.5)]),
    "xgboost": (make_xgb, [dict(max_depth=d, learning_rate=lr, n_estimators=n)
                           for d in (2, 3, 4) for lr, n in ((0.05, 200), (0.05, 400), (0.1, 200))]),
}


def fit_eval(maker, numeric, categorical, params, train, valid, target):
    cols = numeric + categorical
    model = maker(numeric, categorical, **params).fit(train[cols], train[target])
    p = model.predict_proba(valid[cols])[:, 1]
    return model, p, evaluate_scores(valid[target], p)


def feature_sets(cfg: dict) -> dict[str, tuple[list[str], list[str]]]:
    g = cfg["feature_groups"]

    def combo(*names):
        return (sum((g[n]["numeric"] for n in names), []), sum((g[n]["categorical"] for n in names), []))

    return {"core": combo("core"), "core+pricing": combo("core", "pricing"),
            "core+geography": combo("core", "geography"),
            "core+pricing+geography": combo("core", "pricing", "geography")}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_feature_config()
    numeric, categorical = enabled_features(cfg)
    target = cfg["target"]
    train, valid = load_split("train"), load_split("valid")
    y_va = valid[target]
    log.info("core features: %d | train %d | valid %d (%d defaults)", len(numeric + categorical),
             len(train), len(valid), int(y_va.sum()))

    best_c = json.loads((PROJECT_ROOT / "reports" / "credit_baseline_metrics.json").read_text())["selected_C"]
    results: dict[str, dict] = {}
    preds: dict[str, object] = {}
    models: dict[str, object] = {}
    best_params: dict[str, dict] = {"logreg": {"C": best_c}}

    m, p, ev = fit_eval(make_logreg, numeric, categorical, {"C": best_c}, train, valid, target)
    results["logreg"], preds["logreg"], models["logreg"] = ev, p, m

    for name, (maker, grid) in GRIDS.items():
        rows = []
        for params in grid:
            _, _, ev = fit_eval(maker, numeric, categorical, params, train, valid, target)
            rows.append({**params, **{k: ev[k] for k in SHOW}})
        gdf = pd.DataFrame(rows)
        log.info("%s grid (validation):\n%s", name, gdf.round(4).to_string(index=False))
        params = grid[int(gdf[SELECT].idxmax())]
        best_params[name] = params
        m, p, ev = fit_eval(maker, numeric, categorical, params, train, valid, target)
        results[name], preds[name], models[name] = ev, p, m
        log.info("%s selected: %s", name, params)

    comp = pd.DataFrame({k: {s: v[s] for s in SHOW} for k, v in results.items()})
    log.info("model comparison (validation):\n%s", comp.round(4).to_string())

    rows = []
    for name in ("decision_tree", "random_forest", "xgboost"):
        for metric in ("roc_auc", "pr_auc"):
            r = paired_bootstrap_diff(y_va, preds[name], preds["logreg"], metric)
            rows.append({"model_vs_logreg": name, "metric": metric, **{k: round(v, 4) for k, v in r.items()}})
    log.info("paired bootstrap, 95%% interval of (model - logreg):\n%s", pd.DataFrame(rows).to_string(index=False))

    # ---- ablation: do pricing / geography features change anything?
    abl_rows = []
    for label, (num, cat) in feature_sets(cfg).items():
        for mname, maker in (("logreg", make_logreg), ("xgboost", make_xgb)):
            _, _, ev = fit_eval(maker, num, cat, best_params[mname], train, valid, target)
            abl_rows.append({"features": label, "model": mname, **{k: ev[k] for k in ("roc_auc", "pr_auc", "brier")}})
    abl = pd.DataFrame(abl_rows)
    log.info("feature-group ablation (validation):\n%s", abl.round(4).to_string(index=False))

    xgb_model = models["xgboost"]
    imp = pd.Series(xgb_model.named_steps["clf"].feature_importances_,
                    index=xgb_model.named_steps["prep"].get_feature_names_out()).sort_values(ascending=False)
    log.info("XGBoost gain importance (top 10; SHAP later):\n%s", imp.head(10).round(4).to_string())

    (PROJECT_ROOT / "models").mkdir(exist_ok=True)
    for name, m in models.items():
        joblib.dump(m, PROJECT_ROOT / "models" / f"credit_{name}_candidate.joblib")
    comp.to_csv(PROJECT_ROOT / "reports" / "credit_model_comparison.csv")
    abl.to_csv(PROJECT_ROOT / "reports" / "credit_ablation.csv", index=False)
    (PROJECT_ROOT / "reports" / "credit_best_params.json").write_text(json.dumps(best_params, indent=2))
    log.info("saved candidates, comparison, ablation, best params")


if __name__ == "__main__":
    main()