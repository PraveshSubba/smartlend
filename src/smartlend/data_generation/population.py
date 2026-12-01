"""Synthetic population: customers, vehicles, applications, bureau data, approval decisions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from smartlend.data_generation.calibration import bisect_intercept
from smartlend.data_generation.reference import (
    BUSINESS_CATEGORIES, EMPLOYMENT, EMPLOYMENT_BUREAU_ADJ, EMPLOYMENT_RISK,
    STATE_RISK, STATES, TENURES, VEHICLE_SPEC,
)
from smartlend.finance.loan_math import emi_reducing_vec

# Affordability: planned EMI / income ~ Beta(mean, kappa). SIMULATION ASSUMPTIONS.
EMI_RATIO_MEAN = {"salaried": 0.28, "self_employed_professional": 0.22, "self_employed_business": 0.30,
                  "transport_operator": 0.35, "agriculturist": 0.38}
EMI_RATIO_KAPPA = 16.4
MIN_INCOME = 10_000.0


def _make_branches(rng: np.random.Generator):
    rows, ids_by_state, bid = [], {}, 0
    for state, (region, _, cities) in STATES.items():
        ids_by_state[state] = []
        for city in cities:
            bid += 1
            ids_by_state[state].append(bid)
            opened = pd.Timestamp("1995-01-01") + pd.Timedelta(days=int(rng.integers(0, 365 * 24)))
            rows.append(dict(branch_id=bid, branch_code=f"BR{bid:03d}", branch_name=f"{city} Branch",
                             city=city, state=state, region=region, opened_date=opened.date()))
    return pd.DataFrame(rows), ids_by_state


def build_population(cfg: dict, rng: np.random.Generator) -> dict:
    n = int(cfg["n_customers"])
    branches, ids_by_state = _make_branches(rng)

    # ---- dates (sorted so ids increase with time)
    start = np.datetime64(cfg["application_start"], "D")
    span = int((np.datetime64(cfg["application_end"], "D") - start).astype(int))
    app_date = start + np.sort(rng.integers(0, span + 1, n)).astype("timedelta64[D]")

    # ---- geography
    states = list(STATES)
    w_state = np.array([STATES[s][1] for s in states])
    w_state = w_state / w_state.sum()
    branch_state = rng.choice(states, size=n, p=w_state)
    branch_id = np.zeros(n, dtype=int)
    for s in states:
        m = branch_state == s
        branch_id[m] = rng.choice(ids_by_state[s], size=int(m.sum()))
    home_state = np.where(rng.random(n) < 0.92, branch_state, rng.choice(states, size=n, p=w_state))

    # ---- latent (unobservable) traits: discipline z, frailty eps
    z = rng.normal(size=n)
    eps = rng.normal(size=n)

    # ---- customer attributes (income is derived later from affordability)
    emp_names = list(EMPLOYMENT)
    emp = rng.choice(emp_names, size=n, p=[EMPLOYMENT[e]["share"] for e in emp_names])
    age = np.clip(rng.normal(38, 9, n), 21, 65)

    business_category = np.full(n, None, dtype=object)
    for e, cats in BUSINESS_CATEGORIES.items():
        m = emp == e
        business_category[m] = rng.choice(cats, size=int(m.sum()))
    vintage = np.round(np.minimum(age - 20, rng.exponential(6, n)), 1)
    vintage = np.where(emp == "salaried", np.nan, vintage)
    vintage = np.where(rng.random(n) < cfg["missing"]["business_vintage"], np.nan, vintage)

    dob = app_date - np.rint(age * 365.25).astype("int64").astype("timedelta64[D]")
    created = app_date - rng.integers(0, 31, n).astype("timedelta64[D]")

    # ---- vehicles
    cat = np.empty(n, dtype=object)
    for name, spec in EMPLOYMENT.items():
        m = emp == name
        keys = list(spec["vehicles"])
        p = np.array(list(spec["vehicles"].values()))
        cat[m] = rng.choice(keys, size=int(m.sum()), p=p / p.sum())

    def vspec(key):
        return np.array([VEHICLE_SPEC[c][key] for c in cat], dtype=float)

    is_new = rng.random(n) < vspec("new_share")
    veh_age = np.where(is_new, 0, rng.integers(1, 10, n))
    app_year = app_date.astype("datetime64[Y]").astype(int) + 1970
    value = vspec("median") * np.exp(vspec("sigma") * rng.normal(size=n)) * 0.88 ** veh_age
    value = np.round(value, -3)
    maker = np.empty(n, dtype=object)
    for c, spec in VEHICLE_SPEC.items():
        m = cat == c
        maker[m] = rng.choice(spec["makers"], size=int(m.sum()))
    model_name = np.array([f"{mk} M{k}" for mk, k in zip(maker, rng.integers(1, 8, n))])

    vehicles = pd.DataFrame({
        "vehicle_id": np.arange(1, n + 1), "vehicle_category": cat, "manufacturer": maker,
        "model_name": model_name, "manufacture_year": app_year - veh_age,
        "is_new": is_new, "vehicle_value": value,
    })

    # ---- loan structure
    self_emp = np.isin(emp, ["self_employed_business", "self_employed_professional"])
    dp_pct = np.clip(rng.beta(3, 9, n) + 0.06 * (~is_new) + 0.04 * self_emp, 0.05, 0.50)
    requested = np.minimum(np.maximum(np.round(value * (1 - dp_pct), -3), 50_000), value * 0.95)
    down = value - requested
    ltv = requested / value
    tenure = np.zeros(n, dtype=int)
    for c, spec in VEHICLE_SPEC.items():
        m = cat == c
        tenure[m] = rng.choice(TENURES, size=int(m.sum()), p=spec["tenure_p"])
    tenure = np.where(veh_age >= 5, np.minimum(tenure, 48), tenure)

    # ---- bureau and history (NULL bureau = new to credit)
    bureau = np.clip(np.rint(705 + 55 * z + 22 * rng.normal(size=n)
                             + np.array([EMPLOYMENT_BUREAU_ADJ.get(e, 0) for e in emp])), 300, 900)
    ntc = rng.random(n) < (0.07 + 0.10 * (emp == "agriculturist") + 0.08 * (age < 26))
    bureau_filled = np.where(ntc, 650, bureau)
    prev_del = np.where(ntc, 0, np.minimum(rng.poisson(np.clip(np.exp(-0.8 - 0.7 * z), 0, 3)), 6))
    prev_def = np.where(ntc, 0, np.minimum(rng.poisson(np.clip(0.02 * np.exp(-0.9 * z), 0, 0.5)), 3))
    active_loans = np.where(ntc, 0, rng.poisson(0.9, n))

    # ---- pricing (risk-based on observable bureau; flagged for Phase 8 leakage review)
    spread = np.clip((720 - bureau_filled) / 100 * 1.5, -1.0, 4.5)
    rate = vspec("base_rate") + spread + 1.5 * ntc + 1.5 * (~is_new) + rng.normal(0, 0.4, n)
    rate = np.round(np.clip(rate, 7, 24), 2)
    emi = np.round(emi_reducing_vec(requested, rate, tenure), 2)

    # ---- income derived from affordability: income = EMI / ratio (disciplined borrowers a bit more conservative)
    mean_r = np.array([EMI_RATIO_MEAN[e] for e in emp])
    ratio = rng.beta(mean_r * EMI_RATIO_KAPPA, (1 - mean_r) * EMI_RATIO_KAPPA) * np.exp(-0.05 * z)
    ratio = np.clip(ratio, 0.05, 0.85)
    true_income = np.maximum(np.round(emi / ratio, -2), MIN_INCOME)
    emi_ratio = emi / true_income
    miss_p = np.where(emp == "agriculturist", cfg["missing"]["income_agriculturist"],
                      cfg["missing"]["income_default"])
    income_obs = np.where(rng.random(n) < miss_p, np.nan, true_income)
    obligations = np.round(active_loans * true_income * rng.uniform(0.05, 0.12, n), -2)

    customers = pd.DataFrame({
        "customer_id": np.arange(1, n + 1), "date_of_birth": pd.to_datetime(dob),
        "employment_type": emp, "business_category": business_category,
        "monthly_income": income_obs, "business_vintage_yrs": vintage,
        "home_state": home_state, "created_date": pd.to_datetime(created),
    })

    # ---- hidden risk score w (drives later repayment behaviour). Documented in docs.
    heavy_burden_volatile = (emi_ratio > 0.45) & np.isin(emp, ["transport_operator", "agriculturist"])
    risk_w = (
        0.9 * (-z) + 0.6 * eps                           # unobservable traits
        + 4.0 * np.maximum(emi_ratio - 0.30, 0)           # EMI burden hinge
        + 3.0 * np.maximum(ltv - 0.80, 0)                 # high leverage
        + 0.30 * prev_del + 0.50 * (prev_def > 0)
        + vspec("risk") + np.array([EMPLOYMENT_RISK[e] for e in emp])
        + np.array([STATE_RISK[s] for s in branch_state])
        + 0.25 * (~is_new) + 0.15 * (veh_age >= 5)
        + 0.30 * heavy_burden_volatile
    )

    # ---- approval (officer sees true documents; noisy, calibrated to target rate)
    score_a = (0.012 * (bureau_filled - 650) - 4.0 * np.maximum(emi_ratio - 0.35, 0)
               - 3.0 * np.maximum(ltv - 0.85, 0) - 0.8 * (prev_def > 0) - 0.25 * prev_del
               - 0.5 * ntc + rng.normal(0, 1.2, n))
    u = rng.random(n)
    c0 = bisect_intercept(lambda c: float((u < expit(c + score_a)).mean()), cfg["approval_target_rate"])
    approved = u < expit(c0 + score_a)

    decision_date = app_date + rng.integers(1, 8, n).astype("timedelta64[D]")
    disb = decision_date + rng.integers(3, 11, n).astype("timedelta64[D]")
    disb_month = disb.astype("datetime64[M]")
    day = np.minimum((disb - disb_month.astype("datetime64[D]")).astype(int) + 1, 28)
    first_emi = (disb_month + 1).astype("datetime64[D]") + (day - 1).astype("timedelta64[D]")

    applications = pd.DataFrame({
        "application_id": np.arange(1, n + 1), "customer_id": np.arange(1, n + 1),
        "vehicle_id": np.arange(1, n + 1), "branch_id": branch_id,
        "application_date": pd.to_datetime(app_date), "requested_amount": requested,
        "down_payment": down, "tenure_months": tenure, "interest_rate_pct": rate,
        "decision": np.where(approved, "approved", "rejected"),
        "decision_date": pd.to_datetime(decision_date),
    })
    assessments = pd.DataFrame({
        "assessment_id": np.arange(1, n + 1), "application_id": np.arange(1, n + 1),
        "bureau_score": pd.array(np.where(ntc, np.nan, bureau), dtype="Int64"),
        "active_loans_count": active_loans, "existing_monthly_obligations": obligations,
        "previous_defaults_count": prev_def, "previous_delinquency_count": prev_del,
        "assessed_date": pd.to_datetime(app_date),
    })
    book = pd.DataFrame({
        "application_id": np.arange(1, n + 1), "approved": approved,
        "vehicle_category": cat, "employment_type": emp, "state": branch_state,
        "principal": requested, "rate": rate, "emi": emi, "tenure_months": tenure,
        "disbursement_date": pd.to_datetime(disb), "first_emi_date": pd.to_datetime(first_emi),
        "risk_w": risk_w,
    })
    truth = pd.DataFrame({"application_id": np.arange(1, n + 1), "latent_discipline_z": z,
                          "latent_frailty": eps, "true_income": true_income, "risk_w": risk_w,
                          "approved": approved})
    return dict(branches=branches, customers=customers, vehicles=vehicles,
                loan_applications=applications, credit_assessments=assessments,
                book=book, truth=truth)