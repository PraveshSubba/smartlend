"""Phase 11b: one-time evaluation on the sealed TEST split. Refuses to run twice (use --force knowingly).

Usage (project root):  python scripts/evaluate_credit_test.py
"""
from __future__ import annotations

import argparse
import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from smartlend.config import PROJECT_ROOT
from smartlend.evaluation.metrics import (
    bootstrap_metric_ci, decile_table, evaluate_scores, paired_bootstrap_diff, threshold_report,
)
from smartlend.features.credit_risk import enabled_features, load_feature_config
from smartlend.models.calibration import calibration_slope_intercept, expected_calibration_error, reliability_bins
from smartlend.models.credit_risk import load_split
from smartlend.models.risk_bands import assign_bands, band_table, load_policy
log = logging.getLogger("evaluate_credit_test")
FLAG = PROJECT_ROOT / "reports" / ".test_evaluated"
SHOW = ["roc_auc", "gini", "pr_auc", "ks", "brier", "brier_skill", "log_loss", "ece", "cal_slope",
        "mean_pred", "recall_top_10pct", "lift_top_10pct"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    if FLAG.exists() and not ap.parse_args().force:
        log.error("test set already evaluated (%s). Repeated looks at the test set invalidate it.", FLAG.name)
        raise SystemExit(1)

    cfg = load_feature_config()
    numeric, categorical = enabled_features(cfg)
    cols, target = numeric + categorical, cfg["target"]
    policy = load_policy()
    train, test = load_split("train"), load_split("test")
    y = test[target].to_numpy()
    ead = float(np.exp(train["log_principal"]).mean())
    log.info("TEST n=%d defaults=%d prevalence=%.4f period %s -> %s", len(y), y.sum(), y.mean(),
             pd.to_datetime(test["disbursement_date"]).min().date(), pd.to_datetime(test["disbursement_date"]).max().date())

    raw, cal = {}, {}
    for name in (policy["champion"], policy["challenger"]):
        model = joblib.load(PROJECT_ROOT / "models" / f"credit_{name}_candidate.joblib")
        calibrator = joblib.load(PROJECT_ROOT / "models" / f"credit_{name}_calibrator.joblib")
        raw[name] = model.predict_proba(test[cols])[:, 1]
        cal[name] = calibrator.predict(raw[name])

    rows = {}
    for name in raw:
        for variant, p in (("raw", raw[name]), ("calibrated", cal[name])):
            ev = evaluate_scores(y, p)
            slope, _ = calibration_slope_intercept(y, p)
            ev.update({"ece": expected_calibration_error(y, p), "cal_slope": slope, "mean_pred": float(p.mean())})
            rows[f"{name}_{variant}"] = {k: ev[k] for k in SHOW}
    summary = pd.DataFrame(rows)
    log.info("test metrics (prevalence %.4f):\n%s", y.mean(), summary.round(4).to_string())

    champ, chall = policy["champion"], policy["challenger"]
    ci = {m: bootstrap_metric_ci(y, raw[champ], m) for m in ("roc_auc", "pr_auc")}
    diff = {m: paired_bootstrap_diff(y, raw[chall], raw[champ], m) for m in ("roc_auc", "pr_auc")}
    log.info("champion %s 95%% intervals: %s", champ, {m: {k: round(v, 4) for k, v in d.items()} for m, d in ci.items()})
    log.info("challenger - champion (paired bootstrap): %s",
             {m: {k: round(v, 4) for k, v in d.items()} for m, d in diff.items()})

    t50 = threshold_report(y, cal[champ], 0.5)
    log.info("threshold 0.5 (accuracy trap): %s", {k: round(v, 4) for k, v in t50.items()})
    log.info("deciles, calibrated %s (1 = riskiest):\n%s", champ, decile_table(y, cal[champ]).round(4).to_string(index=False))

    frozen = json.loads((PROJECT_ROOT / "reports" / "credit_calibration.json").read_text(encoding="utf-8"))
    t_med, t_high = frozen["t_medium"], frozen["t_high"]
    bands = assign_bands(cal[champ], t_med, t_high)
    bt = band_table(y, cal[champ], bands)
    log.info("RISK BANDS on test (thresholds medium=%.4f, high=%.4f, from policy, not fitted on test):\n%s",
             t_med, t_high, bt.round(4).to_string(index=False))
    high_share = float(bt.loc[bt["band"] == "high", "share"].iloc[0])
    log.info("high-band share %.3f vs review capacity %.3f -> %s", high_share, policy["review_capacity_share_max"],
             "within capacity" if high_share <= policy["review_capacity_share_max"] else "EXCEEDS capacity")
    log.info("monotone observed rates across bands: %s", bool(bt["observed_rate"].is_monotonic_increasing))

    seg = []
    for col in ("vehicle_category", "employment_type"):
        for key, g in test.assign(p=cal[champ]).groupby(col):
            if g[target].sum() >= 10 and g[target].nunique() == 2:
                seg.append({"segment": f"{col}={key}", "n": len(g), "defaults": int(g[target].sum()),
                            "auc": roc_auc_score(g[target], g["p"]), "mean_pd": g["p"].mean(),
                            "observed": g[target].mean()})
    segdf = pd.DataFrame(seg)
    log.info("segment performance (segments with >= 10 defaults):\n%s", segdf.round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for label, p in ((f"{champ} raw", raw[champ]), (f"{champ} calibrated", cal[champ])):
        r = reliability_bins(y, p)
        ax.plot(r["mean_predicted"], r["observed_rate"], marker="o", label=label)
    ax.plot([0, 0.5], [0, 0.5], "k--", lw=1)
    ax.set_xlabel("mean predicted PD")
    ax.set_ylabel("observed default rate")
    ax.set_title("Test-set reliability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "reports" / "figures" / "credit_test_calibration.png", dpi=130)
    plt.close(fig)

    summary.to_csv(PROJECT_ROOT / "reports" / "credit_test_metrics.csv")
    bt.to_csv(PROJECT_ROOT / "reports" / "credit_test_bands.csv", index=False)
    segdf.to_csv(PROJECT_ROOT / "reports" / "credit_test_segments.csv", index=False)
    (PROJECT_ROOT / "reports" / "credit_test_summary.json").write_text(json.dumps(
        {"champion": champ, "intervals": ci, "challenger_minus_champion": diff,
         "thresholds": {"medium": t_med, "high": t_high}}, indent=2), encoding="utf-8")
    FLAG.write_text("test split evaluated once; do not tune on it\n", encoding="utf-8")
    log.info("done; test flag written")


if __name__ == "__main__":
    main()