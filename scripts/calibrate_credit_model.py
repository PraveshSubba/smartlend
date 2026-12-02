"""Phase 11a: choose and fit probability calibrators using VALIDATION data only (test stays sealed).

Usage (project root):  python scripts/calibrate_credit_model.py
"""
from __future__ import annotations

import copy
import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

from smartlend.config import PROJECT_ROOT
from smartlend.features.credit_risk import enabled_features, load_feature_config
from smartlend.models.calibration import (
    calibration_slope_intercept, expected_calibration_error, make_calibrator, reliability_bins,
)
from smartlend.models.credit_risk import load_split
from smartlend.models.risk_bands import (
    assign_bands, band_table, final_thresholds, load_policy, thresholds_from_policy,
)
log = logging.getLogger("calibrate_credit_model")
MODELS = ["logreg", "xgboost"]
METHODS = ["none", "platt", "isotonic"]
MIN_LOGLOSS_GAIN = 0.0005     # do not add a transform for noise-level improvements


def oof_calibrated(p: np.ndarray, y: np.ndarray, method: str, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    out = np.zeros(len(p))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(p, y):
        out[te] = make_calibrator(method).fit(p[tr], y[tr]).predict(p[te])
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_feature_config()
    numeric, categorical = enabled_features(cfg)
    cols, target = numeric + categorical, cfg["target"]
    policy = load_policy()

    train, valid = load_split("train"), load_split("valid")
    y = valid[target].to_numpy()
    ead = float(np.exp(train["log_principal"]).mean())
    log.info("validation n=%d, prevalence=%.4f | mean EAD (train principal) = Rs %.0f", len(y), y.mean(), ead)

    choice, raws, calibrators, oofs_by_model = {}, {}, {}, {}
    for name in MODELS:
        model = joblib.load(PROJECT_ROOT / "models" / f"credit_{name}_candidate.joblib")
        raw = model.predict_proba(valid[cols])[:, 1]
        raws[name] = raw
        rows, oofs = [], {}
        for method in METHODS:
            oof = oof_calibrated(raw, y, method)
            oofs[method] = oof
            slope, icpt = calibration_slope_intercept(y, oof)
            rows.append({"method": method, "brier": brier_score_loss(y, oof), "log_loss": log_loss(y, oof),
                         "ece": expected_calibration_error(y, oof), "cal_slope": slope,
                         "cal_intercept": icpt, "mean_pred": oof.mean()})
        tab = pd.DataFrame(rows)
        log.info("%s calibration comparison (validation, 5-fold out-of-fold):\n%s",
                 name, tab.round(4).to_string(index=False))
        base_ll = float(tab.loc[tab["method"] == "none", "log_loss"].iloc[0])
        best = tab.loc[tab["log_loss"].idxmin()]
        method = str(best["method"]) if base_ll - float(best["log_loss"]) >= MIN_LOGLOSS_GAIN else "none"
        log.info("%s -> chosen calibrator: %s", name, method)
        calibrators[name] = make_calibrator(method).fit(raw, y)
        joblib.dump(calibrators[name], PROJECT_ROOT / "models" / f"credit_{name}_calibrator.joblib")
        choice[name] = {"method": method, "table": tab.round(5).to_dict(orient="records")}
        oofs_by_model[name] = oofs

    fig, axes = plt.subplots(1, len(MODELS), figsize=(6 * len(MODELS), 5))
    for ax, name in zip(np.atleast_1d(axes), MODELS):
        for method, oof in oofs_by_model[name].items():
            r = reliability_bins(y, oof)
            ax.plot(r["mean_predicted"], r["observed_rate"], marker="o", label=method)
        hi = max(0.4, float(max(raws[name].max() * 0.6, 0.2)))
        ax.plot([0, hi], [0, hi], "k--", lw=1)
        ax.set_title(f"{name}: reliability (validation, out-of-fold)")
        ax.set_xlabel("mean predicted PD")
        ax.set_ylabel("observed default rate")
        ax.legend()
    fig.tight_layout()
    (PROJECT_ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(PROJECT_ROOT / "reports" / "figures" / "credit_calibration_validation.png", dpi=130)
    plt.close(fig)

    # ---- risk-band thresholds and cost sensitivity (validation only)
    champ = policy["champion"]
    p_cal = calibrators[champ].predict(raws[champ])
    rows = []
    for mult in policy["sensitivity"]["cost_multipliers"]:
        pol = copy.deepcopy(policy)
        for k in ("standard_verification", "enhanced_review"):
            pol[k]["cost_inr"] = pol[k]["cost_inr"] * mult
        t_med, t_high = thresholds_from_policy(pol, ead)
        bands = assign_bands(p_cal, t_med, t_high)
        rows.append({"cost_multiplier": mult, "t_medium": t_med, "t_high": t_high,
                     "share_medium": float((bands == "medium").mean()), "share_high": float((bands == "high").mean())})
    sens = pd.DataFrame(rows)
    log.info("band sensitivity to cost assumptions (validation, champion = %s):\n%s", champ,
             sens.round(4).to_string(index=False))
    th = final_thresholds(policy, ead, p_cal)
    t_med, t_high = th["t_medium"], th["t_high"]
    bt = band_table(y, p_cal, assign_bands(p_cal, t_med, t_high))
    log.info("thresholds: %s", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in th.items()})
    log.info("bands at frozen policy:\n%s", bt.round(4).to_string(index=False))

    (PROJECT_ROOT / "reports" / "credit_calibration.json").write_text(
        json.dumps({"choice": choice, "ead": ead, **th}, indent=2),
        encoding="utf-8")
    log.info("saved calibrators and reports")


if __name__ == "__main__":
    main()