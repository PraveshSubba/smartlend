"""Phase 12: SHAP explanations + responsible-AI checks for the Module A champion.
Uses TRAIN and VALIDATION only; the sealed test split is not loaded.

Usage (project root):  python scripts/run_explainability.py
"""
from __future__ import annotations

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from smartlend.config import PROJECT_ROOT
from smartlend.eda.stats import wilson_ci
from smartlend.evaluation.metrics import paired_bootstrap_diff
from smartlend.explainability.shap_utils import (
    explain_one, group_shap, linear_shap, load_explanation_spec, render_explanation, sigmoid,
)
from smartlend.features.credit_risk import build_preprocessor, enabled_features, load_feature_config
from smartlend.models.credit_risk import load_split, make_logreg

log = logging.getLogger("run_explainability")
REPORTS = PROJECT_ROOT / "reports"
FIG = REPORTS / "figures"


def group_table(df: pd.DataFrame, col: str, target: str) -> pd.DataFrame:
    """Observed vs predicted risk and high-band flagging, by group. Intervals are wide: read with care."""
    rows = []
    for key, g in df.groupby(col, observed=True):
        n, d = len(g), int(g[target].sum())
        lo, hi = wilson_ci(d, n)
        pos, neg = g[g[target] == 1], g[g[target] == 0]
        rows.append({"group": f"{col}={key}", "n": n, "defaults": d, "observed_rate": d / n,
                     "ci_low": lo, "ci_high": hi, "mean_pred": g["p"].mean(),
                     "obs_over_pred": (d / n) / g["p"].mean(), "share_flagged_high": g["high"].mean(),
                     "recall_high": pos["high"].mean() if len(pos) else np.nan,
                     "fpr_high": neg["high"].mean() if len(neg) else np.nan})
    return pd.DataFrame(rows)


def save_plots(res, x_display: pd.DataFrame, importance: pd.Series) -> None:
    try:
        fig, ax = plt.subplots(figsize=(7, 6))
        imp = importance.sort_values().tail(15)
        ax.barh(imp.index, imp.values)
        ax.set_xlabel("mean |SHAP| (log-odds)")
        ax.set_title("Global importance: logistic champion (validation)")
        fig.tight_layout()
        fig.savefig(FIG / "shap_global_bar.png", dpi=130)
        plt.close(fig)

        shap.summary_plot(res.values, x_display, feature_names=list(x_display.columns),
                          max_display=15, show=False)
        plt.savefig(FIG / "shap_beeswarm.png", dpi=130, bbox_inches="tight")
        plt.close()

        for feat in ("bureau_score", "emi_to_income", "previous_delinquency_count", "vehicle_age"):
            shap.dependence_plot(feat, res.values, x_display, interaction_index=None, show=False)
            plt.savefig(FIG / f"shap_dependence_{feat}.png", dpi=130, bbox_inches="tight")
            plt.close()
    except Exception as exc:  # plots are non-essential
        log.warning("plotting failed: %s", exc)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = load_feature_config()
    numeric, categorical = enabled_features(cfg)
    cols, target = numeric + categorical, cfg["target"]
    spec = load_explanation_spec()

    train, valid = load_split("train"), load_split("valid")
    valid = valid.reset_index(drop=True)
    y = valid[target].to_numpy()
    model = joblib.load(PROJECT_ROOT / "models" / "credit_logreg_candidate.joblib")
    best_c = json.loads((REPORTS / "credit_best_params.json").read_text())["logreg"]["C"]

    # ---- SHAP: exact linear explanation, with a hard additivity check
    res = linear_shap(model, train[cols], valid[cols])
    logit = res.base_value + res.values.sum(axis=1)
    err = float(np.abs(logit - model.decision_function(valid[cols])).max())
    p_valid = np.array([sigmoid(v) for v in logit])
    assert err < 1e-6, f"SHAP additivity violated: max error {err}"
    assert np.allclose(p_valid, model.predict_proba(valid[cols])[:, 1], atol=1e-6)
    log.info("SHAP additivity check passed (max error %.2e). Base PD (average applicant) = %.4f",
             err, sigmoid(res.base_value))

    grouped = group_shap(res.values, res.columns, categorical)
    importance = grouped.abs().mean().sort_values(ascending=False)
    log.info("global importance, mean |SHAP| by original feature (log-odds):\n%s", importance.round(4).to_string())
    importance.to_csv(REPORTS / "shap_global_logreg.csv", header=["mean_abs_shap"])

    coef = pd.Series(model.named_steps["clf"].coef_[0], index=res.columns)
    cmp_tab = pd.DataFrame({"coef": coef, "mean_abs_shap": np.abs(res.values).mean(axis=0)}, index=res.columns)
    cmp_tab["rank_by_abs_coef"] = cmp_tab["coef"].abs().rank(ascending=False).astype(int)
    cmp_tab["rank_by_shap"] = cmp_tab["mean_abs_shap"].rank(ascending=False).astype(int)
    log.info("coefficient size vs SHAP importance (transformed columns):\n%s",
             cmp_tab.sort_values("mean_abs_shap", ascending=False).head(12).round(4).to_string())

    pre_unscaled = build_preprocessor(numeric, categorical, scale=False).fit(train[cols])
    x_display = pre_unscaled.transform(valid[cols])
    assert list(x_display.columns) == res.columns
    save_plots(res, x_display, importance)

    # ---- local explanations
    picks = {"highest risk": int(np.argmax(p_valid)),
             "typical medium band": int(np.argmin(np.abs(p_valid - 0.06))),
             "lowest risk": int(np.argmin(p_valid))}
    raw_valid = valid[cols]
    for label, i in picks.items():
        ex = explain_one(grouped.iloc[i], raw_valid.iloc[i], res.base_value, spec)
        log.info("applicant (%s), actually defaulted=%d\n%s", label, y[i], render_explanation(ex))
        if label == "typical medium band":
            (REPORTS / "example_explanation.json").write_text(json.dumps(ex, indent=2), encoding="utf-8")

    # ---- do two model families agree on what matters?
    try:
        xgb = joblib.load(PROJECT_ROOT / "models" / "credit_xgboost_candidate.joblib")
        xt = xgb.named_steps["prep"].transform(valid[cols])
        tv = shap.TreeExplainer(xgb.named_steps["clf"]).shap_values(xt)
        gx = group_shap(np.asarray(tv), list(xt.columns), categorical).abs().mean()
        both = pd.DataFrame({"logreg": importance, "xgboost": gx}).dropna()
        rho = float(spearmanr(both["logreg"], both["xgboost"])[0])
        log.info("logreg vs xgboost SHAP importance (Spearman rank correlation %.3f):\n%s", rho,
                 both.sort_values("logreg", ascending=False).head(10).round(4).to_string())
    except Exception as exc:
        log.warning("XGBoost SHAP comparison skipped: %s", exc)

    # ---- responsible AI: group-wise behaviour of the frozen policy (validation data)
    frozen = json.loads((REPORTS / "credit_calibration.json").read_text(encoding="utf-8"))
    fa = valid.copy()
    fa["p"] = p_valid
    fa["high"] = (fa["p"] >= frozen["t_high"]).astype(int)
    fa["age_band"] = pd.cut(fa["age_at_application"], [0, 30, 45, 200], right=False,
                            labels=["<30", "30-44", "45+"])
    overall = pd.DataFrame([{"group": "ALL", "n": len(fa), "defaults": int(y.sum()), "observed_rate": y.mean(),
                             "ci_low": wilson_ci(int(y.sum()), len(fa))[0], "ci_high": wilson_ci(int(y.sum()), len(fa))[1],
                             "mean_pred": fa["p"].mean(), "obs_over_pred": y.mean() / fa["p"].mean(),
                             "share_flagged_high": fa["high"].mean(),
                             "recall_high": fa.loc[fa[target] == 1, "high"].mean(),
                             "fpr_high": fa.loc[fa[target] == 0, "high"].mean()}])
    fair = pd.concat([overall] + [group_table(fa, c, target) for c in ("region", "age_band", "employment_type")],
                     ignore_index=True)
    fair.to_csv(REPORTS / "fairness_by_group_valid.csv", index=False)
    log.info("group-wise behaviour, high band >= %.4f (validation; wide intervals):\n%s",
             frozen["t_high"], fair.round(4).to_string(index=False))

    # ---- age removal test
    num_noage = [c for c in numeric if c != "age_at_application"]
    m2 = make_logreg(num_noage, categorical, C=best_c).fit(train[num_noage + categorical], train[target])
    p2 = m2.predict_proba(valid[num_noage + categorical])[:, 1]
    d_auc = paired_bootstrap_diff(y, p_valid, p2, "roc_auc")
    d_pr = paired_bootstrap_diff(y, p_valid, p2, "pr_auc")
    log.info("with age minus without age: AUC %s | PR-AUC %s",
             {k: round(v, 4) for k, v in d_auc.items()}, {k: round(v, 4) for k, v in d_pr.items()})

    # ---- region proxy test: can the (region-free) features predict region?
    proxy = Pipeline([("prep", build_preprocessor(numeric, categorical, scale=True)),
                      ("clf", LogisticRegression(max_iter=2000))]).fit(train[cols], train["region"])
    auc_region = roc_auc_score(valid["region"], proxy.predict_proba(valid[cols]), multi_class="ovr",
                               average="macro", labels=proxy.classes_)
    log.info("region proxy test: macro one-vs-rest AUC of predicting region from model features = %.3f "
             "(0.5 = no information)", auc_region)
    log.info("done")


if __name__ == "__main__":
    main()