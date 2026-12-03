"""Credit-risk scoring: raw applicant -> features -> calibrated PD, risk band, reasons, next step."""
from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from smartlend.config import PROJECT_ROOT
from smartlend.explainability.shap_utils import LinearShapExplainer, explain_one, group_shap, load_explanation_spec
from smartlend.features.credit_risk import add_derived_features, enabled_features, load_feature_config
from smartlend.finance.loan_math import emi_reducing
from smartlend.models.credit_risk import load_split
from smartlend.models.risk_bands import assign_bands, load_policy

NOTICE = ("Decision support only; not an approval or rejection. Trained on SIMULATED data. "
          "A human credit officer makes the decision.")
EXPLANATION_NOTE = ("Reasons are exact SHAP contributions on the model's log-odds scale, relative to a reference "
                    "applicant. They explain the model, not real-world causes.")
CATEGORICAL_INPUTS = ("employment_type", "vehicle_category")


def read_json(path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class CreditService:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        fcfg = load_feature_config()
        self.numeric, self.categorical = enabled_features(fcfg)
        self.cols = self.numeric + self.categorical
        self.policy = load_policy()
        self.champion = self.policy["champion"]
        if self.champion != "logreg":
            raise RuntimeError("credit service supports the linear champion only (exact SHAP explanations)")
        models = PROJECT_ROOT / "models"
        self.model = joblib.load(models / f"credit_{self.champion}_candidate.joblib")
        self.calibrator = joblib.load(models / f"credit_{self.champion}_calibrator.joblib")
        frozen = json.loads((PROJECT_ROOT / "reports" / "credit_calibration.json").read_text(encoding="utf-8"))
        self.t_medium, self.t_high = float(frozen["t_medium"]), float(frozen["t_high"])
        self.binding = frozen.get("binding")
        self.calibration = frozen["choice"][self.champion]["method"]
        self.explainer = LinearShapExplainer(self.model, load_split("train")[self.cols])
        self.spec = load_explanation_spec()
        self.version = f"credit-{self.champion}-{cfg['versions']['credit']}"
        self.ranges = cfg.get("credit_training_ranges", {})

    # ---- features
    def _warnings(self, a: dict, e2i: float | None) -> list[str]:
        w: list[str] = []
        if a.get("monthly_income") is None:
            w.append("Monthly income not provided: EMI-to-income and DTI are treated as missing.")
        if a.get("bureau_score") is None:
            w.append("No bureau score: treated as new to credit.")
        checks = {"age_at_application": a["age_at_application"], "tenure_months": a["tenure_months"],
                  "vehicle_age": a["vehicle_age"], "emi_to_income": e2i}
        for name, val in checks.items():
            rng = self.ranges.get(name)
            if rng and val is not None and not (rng[0] <= val <= rng[1]):
                w.append(f"{name}={val:g} is outside the range seen in training {rng}; treat the score with caution.")
        return w

    def _build(self, apps: list[dict]):
        rows, derived, warnings = [], [], []
        for a in apps:
            emi = emi_reducing(a["principal_amount"], a["interest_rate_pct"], a["tenure_months"])
            income = a.get("monthly_income")
            e2i = emi / income if income else None
            dti = (emi + a["existing_monthly_obligations"]) / income if income else None
            ltv = a["principal_amount"] / a["vehicle_value"]
            rows.append({
                "age_at_application": a["age_at_application"], "business_vintage_yrs": a.get("business_vintage_yrs"),
                "bureau_score": a.get("bureau_score"), "active_loans_count": a["active_loans_count"],
                "previous_defaults_count": a["previous_defaults_count"],
                "previous_delinquency_count": a["previous_delinquency_count"],
                "monthly_income": income, "principal_amount": a["principal_amount"],
                "vehicle_value": a["vehicle_value"], "vehicle_age": a["vehicle_age"],
                "tenure_months": a["tenure_months"], "ltv": ltv, "emi_to_income": e2i, "dti": dti,
                "employment_type": a["employment_type"], "vehicle_category": a["vehicle_category"]})
            derived.append({"emi": round(emi, 2), "ltv": round(ltv, 4),
                            "emi_to_income": None if e2i is None else round(e2i, 4),
                            "dti": None if dti is None else round(dti, 4)})
            warnings.append(self._warnings(a, e2i))
        df = pd.DataFrame(rows)
        for c in df.columns:
            if c not in CATEGORICAL_INPUTS:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        return add_derived_features(df)[self.cols], derived, warnings

    # ---- scoring
    def score_many(self, apps: list[dict]) -> list[dict[str, Any]]:
        X, derived, warnings = self._build(apps)
        p = np.asarray(self.calibrator.predict(self.model.predict_proba(X)[:, 1]), dtype=float)
        bands = assign_bands(p, self.t_medium, self.t_high)
        res = self.explainer.explain(X)
        grouped = group_shap(res.values, res.columns, self.categorical)

        def conv(items):
            return [{"feature": i["feature"], "label": i["label"], "display_value": i["display_value"],
                     "effect_log_odds": round(i["shap_log_odds"], 4)} for i in items]

        out = []
        for i, a in enumerate(apps):
            ex = explain_one(grouped.iloc[i], X.iloc[i], res.base_value, self.spec, top_k=5)
            out.append({
                "application_ref": a.get("application_ref"),
                "probability_of_default": round(float(p[i]), 5),
                "risk_band": str(bands[i]),
                "suggested_next_step": self.policy["actions"][str(bands[i])],
                "increases_risk": conv(ex["increases_risk"]), "reduces_risk": conv(ex["reduces_risk"]),
                "reference_probability": round(ex["base_probability"], 5),
                "explanation_note": EXPLANATION_NOTE,
                "derived_features": derived[i], "warnings": warnings[i],
                "thresholds": {"medium": round(self.t_medium, 5), "high": round(self.t_high, 5)},
                "scoring_model": {"model_name": self.champion, "model_version": self.version,
                                  "calibration": self.calibration},
                "decision_support_only": NOTICE})
        return out

    def info(self) -> dict:
        return {"model_name": self.champion, "model_version": self.version, "calibration": self.calibration,
                "features": self.cols, "thresholds": {"medium": self.t_medium, "high": self.t_high,
                                                      "high_binding_constraint": self.binding},
                "next_steps": self.policy["actions"], "target": "any month-end DPD > 90 within 12 months",
                "evaluation": read_json(PROJECT_ROOT / "reports" / "credit_test_summary.json"),
                "trained_on": "SIMULATED data"}