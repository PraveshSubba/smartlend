"""Phase 13a: rule benchmarks + Logistic Regression for Module B. TRAIN and VALID only; test stays sealed.

Usage (project root):  python scripts/train_ew_baseline.py
"""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from smartlend.config import PROJECT_ROOT
from smartlend.evaluation.ew_metrics import monthly_capacity_table
from smartlend.evaluation.metrics import evaluate_scores
from smartlend.features.early_warning import load_ew_config
from smartlend.models.credit_risk import make_logreg
from smartlend.models.early_warning import load_ew_split

log = logging.getLogger("train_ew_baseline")
C_GRID = [0.01, 0.1, 1.0]
SETS = {"behaviour": ["behaviour"], "behaviour+account": ["behaviour", "account"],
        "all": ["behaviour", "account", "origination"]}
SHOW = ["roc_auc", "pr_auc", "brier", "ks"]


def combo(cfg: dict, groups: list[str]) -> tuple[list[str], list[str]]:
    g = cfg["feature_groups"]
    return sum((g[n]["numeric"] for n in groups), []), sum((g[n]["categorical"] for n in groups), [])


def summarise(valid: pd.DataFrame, score: np.ndarray, target: str, time_col: str, shares) -> dict:
    ev = evaluate_scores(valid[target], score)
    cap = monthly_capacity_table(valid.assign(s=score), "s", target, time_col, shares)
    out = {k: ev[k] for k in SHOW}
    for _, r in cap.iterrows():
        tag = f"{int(round(r['capacity_share'] * 100))}pct"
        out[f"recall@{tag}"], out[f"precision@{tag}"], out[f"lift@{tag}"] = r["recall"], r["precision"], r["lift"]
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_ew_config()
    target, time_col, shares = cfg["target"], cfg["time_column"], cfg["capacity"]["review_shares"]
    train, valid = load_ew_split("train"), load_ew_split("valid")      # test is NOT loaded
    log.info("train %d rows (rate %.4f) | valid %d rows (rate %.4f)", len(train), train[target].mean(),
             len(valid), valid[target].mean())

    rng = np.random.default_rng(42)
    jitter = rng.random(len(valid)) * 1e-3                              # random tie-breaking for integer-valued rules
    results = {
        "rule_current_dpd": summarise(valid, valid["dpd"].to_numpy() + jitter, target, time_col, shares),
        "rule_max_dpd_3m": summarise(valid, valid["max_dpd_3m"].to_numpy() + jitter, target, time_col, shares),
    }

    best = {"score": -1.0}

    total_models = len(SETS) * len(C_GRID)
    with tqdm(total=total_models, desc="Training EWS models", unit="model") as pbar:

        for label, groups in SETS.items():
            num, cat = combo(cfg, groups)
            cols = num + cat
            rows = []
            for c in C_GRID:
                m = make_logreg(num, cat, C=c).fit(train[cols], train[target])
                p = m.predict_proba(valid[cols])[:, 1]
                rows.append((c, evaluate_scores(valid[target], p)["pr_auc"], m, p))
            c_best, pr, m_best, p_best = max(rows, key=lambda r: r[1])
            results[f"logreg[{label}]"] = summarise(valid, p_best, target, time_col, shares)
            log.info("logreg[%s]: best C=%s (valid PR-AUC %.4f)", label, c_best, pr)
            if label == "all":
                best = {"C": c_best, "model": m_best, "p": p_best, "cols": cols}

    comp = pd.DataFrame(results)
    log.info("validation comparison (capacity metrics are pooled across months):\n%s", comp.round(4).to_string())

    m, p = best["model"], best["p"]
    names = m.named_steps["prep"].get_feature_names_out()
    coef = pd.DataFrame({"feature": names, "coef": m.named_steps["clf"].coef_[0]})
    coef["odds_ratio_per_sd"] = np.exp(coef["coef"])
    log.info("top coefficients (standardised):\n%s",
             coef.reindex(coef["coef"].abs().sort_values(ascending=False).index).head(12).round(4).to_string(index=False))

    v = valid.assign(p=p)
    for col in ("vintage_year", "region"):
        seg = v.groupby(col).apply(lambda g: pd.Series({"n": len(g), "positives": int(g[target].sum()),
                                                        "rate": g[target].mean(), "mean_pred": g["p"].mean()}),
                                   include_groups=False)
        log.info("calibration by %s (validation):\n%s", col, seg.round(4).to_string())
    log.info("mean predicted %.4f vs observed %.4f", p.mean(), valid[target].mean())

    (PROJECT_ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(m, PROJECT_ROOT / "models" / "ew_logreg_baseline.joblib")
    comp.to_csv(PROJECT_ROOT / "reports" / "ew_baseline_comparison.csv")
    (PROJECT_ROOT / "reports" / "ew_baseline_params.json").write_text(json.dumps({"C": best["C"]}), encoding="utf-8")
    log.info("saved model and comparison")


if __name__ == "__main__":
    main()