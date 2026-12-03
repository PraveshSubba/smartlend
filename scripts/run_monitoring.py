"""Phase 14: monitoring report for Module A (credit) or Module B (early warning).

Usage (project root):
    python scripts/run_monitoring.py --module credit
    python scripts/run_monitoring.py --module ew

Descriptive only. The validation and test periods are scored here for monitoring; results must NOT be used
to tune models on the sealed test period (a real retrain decision needs a fresh holdout).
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
import yaml
from sklearn.metrics import roc_auc_score

from smartlend.config import PROJECT_ROOT
from smartlend.features.credit_risk import enabled_features, load_feature_config
from smartlend.features.early_warning import load_ew_config
from smartlend.models.credit_risk import load_split
from smartlend.models.early_warning import load_ew_split
from smartlend.models.risk_bands import load_policy
from smartlend.monitoring.checks import auc_check, calibration_check, consecutive, overall_status
from smartlend.monitoring.psi import PsiBinner, fit_binners, psi_status, psi_table

log = logging.getLogger("run_monitoring")
MODELS, REPORTS, FIG = PROJECT_ROOT / "models", PROJECT_ROOT / "reports", PROJECT_ROOT / "reports" / "figures"


def setup_credit() -> dict:
    cfg = load_feature_config()
    num, cat = enabled_features(cfg)
    cols, policy = num + cat, load_policy()
    champ_name, chall_name = policy["champion"], policy["challenger"]
    df = pd.concat([load_split(n).assign(split=n) for n in ("train", "valid", "test")], ignore_index=True)
    df["period"] = pd.to_datetime(df["disbursement_date"]).dt.to_period("Q").astype(str)
    champ = joblib.load(MODELS / f"credit_{champ_name}_candidate.joblib")
    cal = joblib.load(MODELS / f"credit_{champ_name}_calibrator.joblib")
    chall = joblib.load(MODELS / f"credit_{chall_name}_candidate.joblib")
    df["p_champ"] = cal.predict(champ.predict_proba(df[cols])[:, 1])
    df["p_chall"] = chall.predict_proba(df[cols])[:, 1]
    return {"df": df, "features": cols, "target": cfg["target"], "champion": champ_name,
            "challenger": chall_name, "structural": []}


def setup_ew() -> dict:
    cfg = load_ew_config()
    num, cat = enabled_features(cfg)
    cols = num + cat
    sel = json.loads((REPORTS / "ew_selection.json").read_text(encoding="utf-8"))
    champ_name = sel["champion"]
    chall_name = "logreg" if champ_name != "logreg" else "xgboost"
    df = pd.concat([load_ew_split(n).assign(split=n) for n in ("train", "valid", "test")], ignore_index=True)
    df["period"] = pd.to_datetime(df[cfg["time_column"]]).dt.to_period("M").astype(str)
    champ = joblib.load(MODELS / f"ew_{champ_name}_candidate.joblib")
    cal = joblib.load(MODELS / "ew_champion_calibrator.joblib")
    chall = joblib.load(MODELS / f"ew_{chall_name}_candidate.joblib")
    df["p_champ"] = cal.predict(champ.predict_proba(df[cols])[:, 1])
    df["p_chall"] = chall.predict_proba(df[cols])[:, 1]
    # book seasoning moves these by construction; reported but excluded from the alert roll-up
    return {"df": df, "features": cols, "target": cfg["target"], "champion": champ_name,
            "challenger": chall_name,
            "structural": ["loan_age_months", "remaining_instalments", "outstanding_ratio"]}


def plot(res: pd.DataFrame, ref_auc: float, name: str, warn: float, alert: float) -> None:
    x = np.arange(len(res))
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    ax = axes[0]
    ax.plot(x, res["score_psi"], marker="o", label="score PSI")
    ax.plot(x, res["max_feature_psi"], marker="s", label="max feature PSI (monitored)")
    ax.axhline(warn, color="orange", ls="--", lw=1)
    ax.axhline(alert, color="red", ls="--", lw=1)
    ax.set_title("Drift (PSI)")
    ax.legend()
    ax = axes[1]
    yerr = [(res["observed"] - res["ci_low"]).clip(lower=0), (res["ci_high"] - res["observed"]).clip(lower=0)]
    ax.errorbar(x, 100 * res["observed"], yerr=[100 * yerr[0], 100 * yerr[1]], marker="o", capsize=3,
                label="observed (95% CI)")
    ax.plot(x, 100 * res["mean_pred"], marker="s", label="mean predicted")
    ax.set_title("Calibration over time (%)")
    ax.legend()
    ax = axes[2]
    ax.plot(x, res["auc"], marker="o", label="champion")
    ax.plot(x, res["challenger_auc"], marker="s", label="challenger")
    ax.axhline(ref_auc, color="gray", ls="--", lw=1, label="validation AUC")
    ax.set_title("AUC over time")
    ax.legend()
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(res["period"], rotation=45, ha="right")
    fig.suptitle(f"Monitoring: {name}")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"monitoring_{name}.png", dpi=130)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", choices=["credit", "ew"], required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "monitoring.yaml").read_text(encoding="utf-8"))
    pc, cc, fc = cfg["psi"], cfg["calibration"], cfg["performance"]

    ctx = setup_credit() if args.module == "credit" else setup_ew()
    df, feats, target = ctx["df"], ctx["features"], ctx["target"]
    ref, mon = df[df["split"] == "train"], df[df["split"] != "train"]
    periods = sorted(mon["period"].unique())
    val = df[df["split"] == "valid"]
    ref_auc = float(roc_auc_score(val[target], val["p_champ"]))
    log.info("module=%s champion=%s challenger=%s | reference (train) n=%d | %d monitoring periods | "
             "validation AUC (reference) = %.4f", args.module, ctx["champion"], ctx["challenger"], len(ref),
             len(periods), ref_auc)

    tdrift = df.groupby("period").agg(split=("split", "first"), n=(target, "size"),
                                      positives=(target, "sum"), rate=(target, "mean"))
    log.info("target drift: outcome rate by period (all periods):\n%s", tdrift.round(4).to_string())

    binners = fit_binners(ref, feats, pc["n_bins"], pc["max_categories"])
    score_binner = PsiBinner(pc["n_bins"], pc["max_categories"]).fit(ref["p_champ"])

    half = ref.sample(frac=0.5, random_state=42)
    floor = psi_table(fit_binners(half, feats, pc["n_bins"], pc["max_categories"]), ref.drop(half.index))
    log.info("PSI noise floor (random half of train vs the other half): max %.4f, mean %.4f", floor.max(), floor.mean())

    rows, fpsi = [], {}
    for per in periods:
        g = mon[mon["period"] == per]
        y = g[target].to_numpy()
        f_psi = psi_table(binners, g)
        fpsi[per] = f_psi
        monitored = f_psi.drop(labels=[c for c in ctx["structural"] if c in f_psi.index])
        n_red, n_amber = int((monitored > pc["alert"]).sum()), int((monitored > pc["warn"]).sum())
        feat_status = "red" if n_red >= pc["red_feature_count"] else ("amber" if n_amber > 0 else "green")
        score_psi = score_binner.psi(g["p_champ"])
        score_status = psi_status(score_psi, pc["warn"], pc["alert"])
        cal = calibration_check(y, g["p_champ"], cc["ratio_band"], cc["alpha"])
        auc = auc_check(y, g["p_champ"], ref_auc, fc["max_auc_drop"], fc["min_positives"])
        chall_auc = float(roc_auc_score(y, g["p_chall"])) if auc["enough_data"] else float("nan")
        status = overall_status([score_status, feat_status, "amber" if cal["flag"] else "green",
                                 "red" if auc["flag"] else "green"])
        rows.append({"period": per, "split": g["split"].iloc[0], "n": len(g), "positives": int(y.sum()),
                     "observed": cal["observed"], "mean_pred": cal["mean_pred"], "ratio": cal["ratio"],
                     "ci_low": cal["ci_low"], "ci_high": cal["ci_high"], "cal_flag": cal["flag"],
                     "auc": auc["auc"], "auc_drop": auc["drop"], "auc_flag": auc["flag"],
                     "challenger_auc": chall_auc, "score_psi": score_psi,
                     "max_feature_psi": float(monitored.max()), "top_feature": monitored.idxmax(),
                     "n_feat_amber": n_amber, "n_feat_red": n_red, "status": status})
    res = pd.DataFrame(rows)

    k = cfg["retraining_review"]["consecutive_periods"]
    res["score_shift_persistent"] = consecutive((res["score_psi"] > pc["alert"]).tolist(), k)
    res["calibration_persistent"] = consecutive(res["cal_flag"].tolist(), k)
    res["ranking_persistent"] = consecutive(res["auc_flag"].tolist(), k)
    res["recommended_action"] = np.select(
        [res["ranking_persistent"], res["calibration_persistent"], res["score_shift_persistent"]],
        ["Retrain review: ranking degraded", "Recalibrate on a recent labelled window",
         "Investigate data / population change"], default="No action")

    show = ["period", "split", "n", "positives", "observed", "mean_pred", "ratio", "cal_flag", "auc", "auc_drop",
            "score_psi", "max_feature_psi", "top_feature", "n_feat_amber", "n_feat_red", "status"]
    log.info("period report (status roll-up excludes structural features %s):\n%s", ctx["structural"] or "none",
             res[show].round(4).to_string(index=False))
    log.info("champion vs challenger AUC by period:\n%s",
             res.assign(diff=res["challenger_auc"] - res["auc"])[["period", "auc", "challenger_auc", "diff"]]
             .round(4).to_string(index=False))
    log.info("retraining review rule (flag persisting %d periods): %s", k,
             res[["period", "recommended_action"]].to_string(index=False))

    fp = pd.DataFrame(fpsi)
    summ = pd.DataFrame({"max_psi": fp.max(axis=1), "mean_psi": fp.mean(axis=1),
                         "periods_amber": (fp > pc["warn"]).sum(axis=1),
                         "periods_red": (fp > pc["alert"]).sum(axis=1)}).sort_values("max_psi", ascending=False)
    log.info("feature drift summary (top 10 of %d):\n%s", len(summ), summ.head(10).round(4).to_string())

    rg = mon[mon["period"].isin(periods[-fc["segment_window_periods"]:])]
    seg = []
    for col in ("region", "employment_type"):
        for key, g in rg.groupby(col):
            y = g[target].to_numpy()
            if y.sum() < fc["segment_min_positives"] or y.sum() == len(y):
                continue
            seg.append({"segment": f"{col}={key}", "n": len(g), "positives": int(y.sum()),
                        "observed": y.mean(), "mean_pred": g["p_champ"].mean(),
                        "ratio": y.mean() / g["p_champ"].mean(), "auc": roc_auc_score(y, g["p_champ"])})
    segdf = pd.DataFrame(seg)
    log.info("segment performance, last %d periods pooled (%s -> %s):\n%s", fc["segment_window_periods"],
             periods[-fc["segment_window_periods"]], periods[-1], segdf.round(4).to_string(index=False))

    REPORTS.mkdir(exist_ok=True)
    res.to_csv(REPORTS / f"monitoring_{args.module}_periods.csv", index=False)
    fp.to_csv(REPORTS / f"monitoring_{args.module}_feature_psi.csv")
    segdf.to_csv(REPORTS / f"monitoring_{args.module}_segments.csv", index=False)
    plot(res, ref_auc, args.module, pc["warn"], pc["alert"])
    log.info("saved reports and figure")


if __name__ == "__main__":
    main()