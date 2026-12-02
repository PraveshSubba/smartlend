"""Phase 7: statistical EDA on the labelled Module A population (exploratory, no model selection).

Usage (project root):  python scripts/run_eda.py
Outputs: reports/eda/*.csv, reports/figures/*.png
"""
from __future__ import annotations

import logging
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from sqlalchemy import text

from smartlend.config import PROJECT_ROOT
from smartlend.database.connection import get_engine
from smartlend.eda.stats import branch_vs_rest, chi2_independence, clt_demo, rate_table

log = logging.getLogger("run_eda")
OUT = PROJECT_ROOT / "reports" / "eda"
FIG = PROJECT_ROOT / "reports" / "figures"

NUMERIC = ["age_at_application", "monthly_income", "business_vintage_yrs", "vehicle_value", "vehicle_age",
           "principal_amount", "down_payment", "tenure_months", "interest_rate_pct", "emi_amount", "ltv",
           "emi_to_income", "dti", "bureau_score", "active_loans_count", "existing_monthly_obligations",
           "previous_defaults_count", "previous_delinquency_count"]
LABEL = "defaulted_12m"


def load() -> pd.DataFrame:
    with get_engine().connect() as conn:
        df = pd.read_sql(text("SELECT * FROM lending.v_credit_risk_base"), conn)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[LABEL] = df[LABEL].astype(int)
    df["disbursement_date"] = pd.to_datetime(df["disbursement_date"])
    return df


def add_bands(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str] | None]]:
    d = df.copy()
    d["bureau_band"] = pd.cut(d["bureau_score"], [0, 650, 700, 750, 901], right=False,
                              labels=["<650", "650-699", "700-749", "750+"]).astype(object)
    d["bureau_band"] = d["bureau_band"].where(d["bureau_score"].notna(), "new_to_credit")
    d["ltv_band"] = pd.cut(d["ltv"], [0, .7, .8, .9, 1.5], right=False,
                           labels=["<70%", "70-80%", "80-90%", "90%+"]).astype(object)
    d["emi_band"] = pd.cut(d["emi_to_income"], [0, .25, .35, .45, 10], right=False,
                           labels=["<25%", "25-35%", "35-45%", "45%+"]).astype(object)
    d["emi_band"] = d["emi_band"].where(d["emi_to_income"].notna(), "income_missing")
    d["vehicle_age_band"] = pd.cut(d["vehicle_age"], [-1, 0, 3, 6, 200],
                                   labels=["new", "1-3y", "4-6y", "7y+"]).astype(object)
    tenures = sorted(d["tenure_months"].unique())
    d["tenure_band"] = d["tenure_months"].astype(int).astype(str) + "m"
    d["cohort_qtr"] = d["disbursement_date"].dt.to_period("Q").astype(str)
    order = {
        "bureau_band": ["new_to_credit", "<650", "650-699", "700-749", "750+"],
        "ltv_band": ["<70%", "70-80%", "80-90%", "90%+"],
        "emi_band": ["income_missing", "<25%", "25-35%", "35-45%", "45%+"],
        "vehicle_age_band": ["new", "1-3y", "4-6y", "7y+"],
        "tenure_band": [f"{int(t)}m" for t in tenures],
        "employment_type": None, "vehicle_category": None, "region": None,
    }
    return d, order


def descriptive(df: pd.DataFrame) -> pd.DataFrame:
    d = df[NUMERIC].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
    d["skew"] = df[NUMERIC].skew()
    d["kurtosis"] = df[NUMERIC].kurt()
    d["missing_pct"] = 100 * df[NUMERIC].isna().mean()
    return d.round(3)


def plot_rates(tables: dict[str, pd.DataFrame], overall: float) -> None:
    cols = 3
    rows = math.ceil(len(tables) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.8 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, t) in zip(axes, tables.items()):
        x = np.arange(len(t))
        ax.bar(x, 100 * t["rate"], yerr=[100 * (t["rate"] - t["ci_low"]), 100 * (t["ci_high"] - t["rate"])],
               capsize=3, color="#4C72B0")
        ax.axhline(100 * overall, color="red", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(t[name], rotation=30, ha="right", fontsize=8)
        ax.set_title(f"12m default rate by {name}", fontsize=10)
        ax.set_ylabel("%")
    for ax in axes[len(tables):]:
        ax.axis("off")
    fig.suptitle("Default rate with 95% Wilson CI (red = portfolio rate)")
    fig.tight_layout()
    fig.savefig(FIG / "default_rates_by_segment.png", dpi=130)
    plt.close(fig)


def plot_vintage(t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(t))
    ax.plot(x, 100 * t["rate"], marker="o")
    ax.fill_between(x, 100 * t["ci_low"], 100 * t["ci_high"], alpha=0.25)
    ax.set_xticks(x)
    ax.set_xticklabels(t["cohort_qtr"], rotation=45, ha="right")
    ax.set_ylabel("12m default rate (%)")
    ax.set_title("12m default rate by disbursement quarter (95% CI)")
    fig.tight_layout()
    fig.savefig(FIG / "vintage_default_rate.png", dpi=130)
    plt.close(fig)


def plot_income_skew(df: pd.DataFrame) -> None:
    inc = df["monthly_income"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].hist(inc, bins=60)
    axes[0].set_title(f"Monthly income (skew = {inc.skew():.2f})")
    axes[1].hist(np.log10(inc), bins=60)
    axes[1].set_title(f"log10(monthly income) (skew = {np.log10(inc).skew():.2f})")
    fig.tight_layout()
    fig.savefig(FIG / "income_distribution.png", dpi=130)
    plt.close(fig)


def plot_corr(df: pd.DataFrame) -> None:
    cols = ["bureau_score", "age_at_application", "monthly_income", "vehicle_age", "ltv", "emi_to_income",
            "tenure_months", "interest_rate_pct", "dti", "previous_delinquency_count", LABEL]
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Spearman correlation")
    fig.tight_layout()
    fig.savefig(FIG / "correlation_heatmap.png", dpi=130)
    plt.close(fig)


def adjusted_model(df: pd.DataFrame) -> pd.DataFrame:
    """Exploratory multivariable logistic regression (all data; NOT the Module A model)."""
    m = df.copy()
    m["bureau_missing"] = m["bureau_score"].isna().astype(int)
    m["bureau_score_f"] = m["bureau_score"].fillna(m["bureau_score"].median())
    m["income_missing"] = m["monthly_income"].isna().astype(int)
    m["emi_to_income_f"] = m["emi_to_income"].fillna(m["emi_to_income"].median()).clip(upper=1.0)
    m["tenure_years"] = m["tenure_months"] / 12
    m["prev_default_flag"] = (m["previous_defaults_count"] > 0).astype(int)
    for c in ["bureau_score_f", "emi_to_income_f", "ltv", "tenure_years", "vehicle_age",
              "previous_delinquency_count"]:
        m[c + "_z"] = (m[c] - m[c].mean()) / m[c].std()
    formula = (f"{LABEL} ~ bureau_score_f_z + bureau_missing + emi_to_income_f_z + income_missing + ltv_z"
               " + tenure_years_z + vehicle_age_z + previous_delinquency_count_z + prev_default_flag"
               " + C(employment_type, Treatment('salaried'))"
               " + C(vehicle_category, Treatment('passenger_car'))"
               " + C(region, Treatment('South'))")
    res = smf.logit(formula, data=m).fit(disp=False)
    ci = res.conf_int()
    out = pd.DataFrame({"odds_ratio": np.exp(res.params), "or_ci_low": np.exp(ci[0]),
                        "or_ci_high": np.exp(ci[1]), "p_value": res.pvalues}).round(4)
    log.info("logit pseudo R2 = %.3f, n = %d", res.prsquared, int(res.nobs))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    df = load()
    df, order = add_bands(df)
    overall = df[LABEL].mean()
    log.info("labelled loans = %d, default rate = %.2f%%", len(df), 100 * overall)

    descriptive(df).to_csv(OUT / "descriptive_stats.csv")

    tables = {}
    for var, o in order.items():
        t = rate_table(df, var, LABEL, o)
        t.to_csv(OUT / f"rate_by_{var}.csv", index=False)
        tables[var] = t
    plot_rates(tables, overall)

    vint = rate_table(df, "cohort_qtr", LABEL)
    vint.to_csv(OUT / "rate_by_cohort_qtr.csv", index=False)
    plot_vintage(vint)
    plot_income_skew(df)
    plot_corr(df)

    chi = pd.DataFrame([chi2_independence(df, v, LABEL) for v in list(order) + ["cohort_qtr"]])
    chi = chi.sort_values("cramers_v", ascending=False).round(5)
    chi.to_csv(OUT / "chi2_cramers_v.csv", index=False)
    log.info("association with default (ranked by Cramer's V):\n%s", chi.to_string(index=False))

    adj = adjusted_model(df)
    adj.to_csv(OUT / "logit_odds_ratios.csv")
    log.info("adjusted odds ratios:\n%s", adj.to_string())

    br = branch_vs_rest(df)
    names = df[["branch_id", "branch_name"]].drop_duplicates()
    br = br.merge(names, on="branch_id").sort_values("p_value").round(5)
    br.to_csv(OUT / "branch_vs_rest.csv", index=False)
    log.info("branches: %d tested, %d with raw p<0.05, %d significant after FDR",
             len(br), int((br["p_value"] < 0.05).sum()), int(br["significant_fdr_5pct"].sum()))

    clt = clt_demo(df["monthly_income"].dropna().to_numpy())
    clt.to_csv(OUT / "clt_demo.csv", index=False)
    log.info("CLT demo (monthly income):\n%s", clt.round(3).to_string(index=False))
    log.info("outputs written to %s and %s", OUT, FIG)


if __name__ == "__main__":
    main()