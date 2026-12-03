"""Early-warning scoring: snapshot features -> delinquency probability, collections tier, recommended action."""
from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from smartlend.config import PROJECT_ROOT
from smartlend.features.credit_risk import enabled_features
from smartlend.features.early_warning import add_ew_features, load_ew_config
from smartlend.models.early_warning import load_ew_split
from smartlend.models.ew_policy import actions_for, assign_tiers, assign_tiers_by_cutoffs, load_ew_policy
from smartlend.serving.credit_service import read_json

NOTICE = ("Prioritisation support for human collections teams. Trained on SIMULATED data. "
          "Never triggers coercive action or escalation on its own.")
INDICATORS_NOTE = "Descriptive facts from the supplied history; they are not model attributions."
NON_NUMERIC = {"loan_ref", "disbursement_date", "vehicle_category"}
MIN_RANK_BATCH = 50


def indicators(r: dict) -> list[str]:
    out: list[str] = []
    if r["dpd"] > 0:
        out.append(f"Currently {int(r['dpd'])} days past due")
    if r["n_unpaid_overdue"] > 0:
        out.append(f"{int(r['n_unpaid_overdue'])} overdue instalment(s) unpaid")
    if r["late_6"] > 0:
        out.append(f"Paid late in {int(r['late_6'])} of the last {int(r['n_recent'])} instalments")
    lag1 = r.get("dpd_lag1") or 0
    if r["dpd"] > lag1:
        out.append(f"Days past due rose by {int(r['dpd'] - lag1)} since last month-end")
    if r["months_30plus_to_date"] > 0:
        out.append(f"Reached 30+ days past due at {int(r['months_30plus_to_date'])} earlier month-end(s)")
    return out


class EwService:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        ecfg = load_ew_config()
        num, cat = enabled_features(ecfg)
        self.cols = num + cat
        sel = json.loads((PROJECT_ROOT / "reports" / "ew_selection.json").read_text(encoding="utf-8"))
        self.champion = sel["champion"]
        models = PROJECT_ROOT / "models"
        self.model = joblib.load(models / f"ew_{self.champion}_candidate.joblib")
        self.calibrator = joblib.load(models / "ew_champion_calibrator.joblib")
        self.calibration = sel["calibrator"]
        self.policy = load_ew_policy()
        valid = load_ew_split("valid")                       # reference scores: validation only, not test
        ref = np.asarray(self.calibrator.predict(self.model.predict_proba(valid[self.cols])[:, 1]))
        self.cutoffs = {t["name"]: float(np.quantile(ref, 1 - t["top_share"])) for t in self.policy["tiers"]}
        self.version = f"ew-{self.champion}-{cfg['versions']['early_warning']}"
        self.ranges = cfg.get("ew_training_ranges", {})

    def _features(self, snaps: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(snaps)
        for c in df.columns:
            if c not in NON_NUMERIC:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        df["disbursement_date"] = pd.to_datetime(df["disbursement_date"])
        return add_ew_features(df)

    def _warnings(self, s: dict) -> list[str]:
        w: list[str] = []
        if s.get("bureau_score") is None:
            w.append("No bureau score: treated as missing.")
        if s.get("emi_to_income") is None:
            w.append("EMI-to-income not provided: treated as missing.")
        for name, rng in self.ranges.items():
            if name in s and s[name] is not None and not (rng[0] <= s[name] <= rng[1]):
                w.append(f"{name}={s[name]:g} is outside the range seen in training {rng}.")
        return w

    def score_many(self, snaps: list[dict], tier_method: str = "reference_cutoffs") -> list[dict[str, Any]]:
        feat = self._features(snaps)
        p = np.asarray(self.calibrator.predict(self.model.predict_proba(feat[self.cols])[:, 1]), dtype=float)
        if tier_method == "rank_in_batch":
            tiers = assign_tiers(pd.DataFrame({"s": p, "m": "batch"}), "s", "m", self.policy["tiers"])
        else:
            tiers = assign_tiers_by_cutoffs(p, self.policy["tiers"], self.cutoffs)
        actions, review = actions_for(list(tiers), feat["dpd"].tolist(), self.policy)
        out = []
        for i, s in enumerate(snaps):
            warnings = self._warnings(s)
            if tier_method == "rank_in_batch" and len(snaps) < MIN_RANK_BATCH:
                warnings.append(f"Batch has fewer than {MIN_RANK_BATCH} accounts: rank-based tiers round up to "
                                "at least one account per tier and are not comparable with the evaluated policy.")
            out.append({
                "loan_ref": s.get("loan_ref"), "delinquency_probability": round(float(p[i]), 5),
                "tier": str(tiers[i]), "tier_method": tier_method, "recommended_action": actions[i],
                "human_review_field_visit": bool(review[i]),
                "early_warning_indicators": indicators(s), "indicators_note": INDICATORS_NOTE,
                "warnings": warnings,
                "scoring_model": {"model_name": self.champion, "model_version": self.version,
                                  "calibration": self.calibration},
                "decision_support_only": NOTICE})
        return out

    def info(self) -> dict:
        return {"model_name": self.champion, "model_version": self.version, "calibration": self.calibration,
                "features": self.cols, "label": "DPD reaches 30+ within 60 days of the snapshot",
                "population": "active loans with DPD <= 29",
                "tiers": self.policy["tiers"], "reference_score_cutoffs": self.cutoffs,
                "field_visit_review_rule": self.policy["field_visit_review"],
                "evaluation": read_json(PROJECT_ROOT / "reports" / "ew_test_summary.json"),
                "trained_on": "SIMULATED data"}