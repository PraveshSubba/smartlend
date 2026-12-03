"""Phase 13b: one-time evaluation of the Module B champion on the sealed TEST split.
Refuses to run twice (use --force knowingly).

Usage (project root):  python scripts/evaluate_ew_test.py
"""
from __future__ import annotations

import argparse
import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from smartlend.config import PROJECT_ROOT
from smartlend.evaluation.ew_metrics import cluster_bootstrap, summarise_scores
from smartlend.features.credit_risk import enabled_features
from smartlend.features.early_warning import load_ew_config
from smartlend.models.calibration import calibration_slope_intercept, expected_calibration_error, reliability_bins
from smartlend.models.early_warning import load_ew_split
from smartlend.models.ew_policy import actions_for, assign_tiers, load_ew_policy

log = logging.getLogger("evaluate_ew_test")
REPORTS, MODELS = PROJECT_ROOT / "reports", PROJECT_ROOT / "models"
FLAG = REPORTS / ".ew_test_evaluated"


def seg_table(t: pd.DataFrame, col: str, target: str) -> pd.DataFrame:
    rows = []
    for key, g in t.groupby(col):
        if g[target].sum() >= 20 and g[target].nunique() == 2:
            rows.append({"segment": f"{col}={key}", "n": len(g), "positives": int(g[target].sum()),
                         "auc": roc_auc_score(g[target], g["p"]), "mean_pred": g["p"].mean(),
                         "observed": g[target].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if FLAG.exists() and not args.force:
        log.error("test set already evaluated (%s). Repeated looks invalidate it.", FLAG.name)
        raise SystemExit(1)

    cfg, policy = load_ew_config(), load_ew_policy()
    numeric, categorical = enabled_features(cfg)
    cols, target, time_col = numeric + categorical, cfg["target"], cfg["time_column"]
    shares = cfg["capacity"]["review_shares"]
    sel = json.loads((REPORTS / "ew_selection.json").read_text(encoding="utf-8"))
    champion = sel["champion"]

    test = load_ew_split("test")
    y, loans = test[target].to_numpy(), test["loan_id"].to_numpy()
    log.info("TEST rows=%d loans=%d positives=%d rate=%.4f | %s -> %s | champion=%s calibrator=%s", len(test),
             len(set(loans)), y.sum(), y.mean(), test[time_col].min().date(), test[time_col].max().date(),
             champion, sel["calibrator"])

    model = joblib.load(MODELS / f"ew_{champion}_candidate.joblib")
    p = joblib.load(MODELS / "ew_champion_calibrator.joblib").predict(model.predict_proba(test[cols])[:, 1])
    jitter = np.random.default_rng(42).random(len(test)) * 1e-3
    rule_cur, rule_max = test["dpd"].to_numpy() + jitter, test["max_dpd_3m"].to_numpy() + jitter

    comp = pd.DataFrame({f"champion_{champion}": summarise_scores(test, p, target, time_col, shares),
                         "rule_current_dpd": summarise_scores(test, rule_cur, target, time_col, shares),
                         "rule_max_dpd_3m": summarise_scores(test, rule_max, target, time_col, shares)})
    log.info("test metrics (AUC within groups: current = DPD 0 at snapshot, late = DPD 1-29):\n%s", comp.round(4).to_string())

    ci = {m: cluster_bootstrap(y, p, loans, metric=m) for m in ("roc_auc", "pr_auc")}
    diff = {m: cluster_bootstrap(y, p, loans, score_b=rule_cur, metric=m) for m in ("roc_auc", "pr_auc")}
    fmt = lambda d: {m: {k: round(v, 4) for k, v in r.items()} for m, r in d.items()}
    log.info("champion 95%% intervals (bootstrap by loan): %s", fmt(ci))
    log.info("champion minus current-DPD rule (bootstrap by loan): %s", fmt(diff))

    slope, icpt = calibration_slope_intercept(y, p)
    log.info("calibration: mean predicted %.4f vs observed %.4f | slope %.3f intercept %.3f | ECE %.4f",
             p.mean(), y.mean(), slope, icpt, expected_calibration_error(y, p))
    log.info("reliability (equal-count bins):\n%s", reliability_bins(y, p).round(4).to_string(index=False))

    tiers = assign_tiers(test.assign(p=p), "p", time_col, policy["tiers"])
    t = test.assign(p=p, tier=tiers,
                    loan_age_band=pd.cut(test["loan_age_months"], [-1, 6, 12, 24, 1000],
                                         labels=["0-6m", "7-12m", "13-24m", "25m+"]).astype(str))
    total_pos, rows = float(t[target].sum()), []
    for name in [x["name"] for x in policy["tiers"]] + ["none"]:
        g = t[t["tier"] == name]
        rows.append({"tier": name, "n": len(g), "share": len(g) / len(t), "positives": int(g[target].sum()),
                     "precision": g[target].mean() if len(g) else np.nan,
                     "share_of_all_positives": g[target].sum() / total_pos,
                     "share_already_late": (g["dpd"] > 0).mean() if len(g) else np.nan,
                     "positives_that_were_current": int(((g["dpd"] == 0) & (g[target] == 1)).sum())})
    tier_tab = pd.DataFrame(rows)
    log.info("TIERS (frozen policy; rank-based per month):\n%s", tier_tab.round(4).to_string(index=False))

    rows = []
    for month, g in t.groupby(time_col):
        top = g.nlargest(max(1, int(round(0.05 * len(g)))), "p")
        rows.append({"month": month.date(), "n": len(g), "positives": int(g[target].sum()),
                     "recall@5pct": top[target].sum() / max(g[target].sum(), 1), "precision@5pct": top[target].mean()})
    monthly = pd.DataFrame(rows)
    log.info("month-by-month stability at 5%% capacity:\n%s", monthly.round(4).to_string(index=False))

    seg = pd.concat([seg_table(t, c, target) for c in ("loan_age_band", "vintage_year", "region", "employment_type")],
                    ignore_index=True)
    log.info("segment performance (>= 20 positives):\n%s", seg.round(4).to_string(index=False))

    last = t[t[time_col] == t[time_col].max()]
    last = last[last["tier"] != "none"].sort_values("p", ascending=False)
    actions, review = actions_for(last["tier"], last["dpd"], policy)
    worklist = pd.DataFrame({"loan_id": last["loan_id"], "snapshot": last[time_col].dt.date, "tier": last["tier"],
                             "risk_score": last["p"].round(4), "dpd": last["dpd"], "max_dpd_3m": last["max_dpd_3m"],
                             "unpaid_overdue_instalments": last["n_unpaid_overdue"], "recommended_action": actions,
                             "human_review_field_visit": review})
    log.info("sample collections worklist, snapshot %s (top 8 of %d accounts):\n%s", last[time_col].max().date(),
             len(worklist), worklist.head(8).to_string(index=False))

    comp.to_csv(REPORTS / "ew_test_metrics.csv")
    tier_tab.to_csv(REPORTS / "ew_test_tiers.csv", index=False)
    monthly.to_csv(REPORTS / "ew_test_monthly.csv", index=False)
    seg.to_csv(REPORTS / "ew_test_segments.csv", index=False)
    worklist.to_csv(REPORTS / "ew_worklist_sample.csv", index=False)
    (REPORTS / "ew_test_summary.json").write_text(json.dumps(
        {"champion": champion, "intervals": ci, "champion_minus_rule": diff}, indent=2), encoding="utf-8")
    FLAG.write_text("test split evaluated once; do not tune on it\n", encoding="utf-8")
    log.info("done; test flag written")


if __name__ == "__main__":
    main()