# SmartLend: Project Defence Document

All data is simulated.Every number below came from a script run in this repository.

## 1. Problem statement
A vehicle-finance NBFC must (a) decide how much scrutiny each loan application deserves, and (b) decide which
borrowers collections should contact first once loans are running. SmartLend builds two separate decision-support
models for these tasks. Neither approves, rejects or escalates anything on its own.

## 2. Business justification
Credit losses and collection effort are the two largest controllable costs in secured retail lending. A ranked,
explained risk score lets a limited review team focus on the riskiest applications, and a monthly prioritised list lets
a limited collections team reach accounts early. Value is measured by recall at a fixed capacity (how many eventual
problems sit in the share of accounts a team can actually handle), not by accuracy.

## 3. Technical architecture
Simulator -> PostgreSQL (10 tables, constraints, indexes) -> SQL analytics -> leakage-audited feature modules ->
scikit-learn / XGBoost models -> calibration and risk bands -> SHAP -> monitoring -> FastAPI -> Streamlit.
All scoring logic lives in `src/smartlend/serving`; the API and dashboard are thin layers over it.

## 4. Dataset
50,000 simulated applications, about 35,000 disbursed loans, about 1.38 million schedule rows, 0.79 million payments,
0.84 million month-end snapshots (2021-01 to 2025-06). Outcomes come from a stochastic month-by-month repayment
process driven by hidden customer traits, a macro stress index (shock in 2022, rise from 2024) and loan seasoning.
No rule on the features gives the label. Rejected applicants are also simulated (kept outside the database) to measure
selection bias: their counterfactual 12-month default rate was 16.7% against 7.0% for approved loans.
Missing values, outliers, class imbalance, categoricals and time dependence are included by design.

## 5. Statistical methods
Descriptive statistics, skewness, Wilson intervals for default rates, chi-square tests with Cramer's V (effect size),
multivariable logistic regression (odds ratios), Benjamini-Hochberg correction across 44 branches (1 of 44 survives),
CLT demonstration, paired and loan-clustered bootstrap, PSI with a measured noise floor, calibration slope and ECE.

## 6. ML methodology
Module A: logistic regression, decision tree, random forest, XGBoost; selection on validation by PR-AUC; paired bootstrap
against the baseline; calibration (none, Platt, isotonic) chosen by out-of-fold log loss; cost-based bands.
Module B: monthly snapshots of active loans at 0-29 DPD; label = reaches 30+ DPD within 60 days; rule benchmarks;
pre-registered selection rule (challenger wins only if the loan-clustered bootstrap interval of the PR-AUC difference
lies entirely above zero); rank-based collections tiers.
Leakage controls: time-based splits with a gap of at least the label horizon, preprocessing fitted on training data only,
automated audits on every dataset build, forbidden-column lists, sealed test sets (scripts refuse a second run).

## 7. Results (test sets, evaluated once)
| | Credit risk | Early warning |
|---|---|---|
| AUC | 0.873 (0.857-0.887) | 0.882 (0.878-0.887) |
| PR-AUC | 0.436 (0.384-0.483) | 0.524 (0.515-0.536) |
| Challenger vs champion | XGBoost: AUC +0.0002 (-0.005, +0.005); no gain | Logistic: lower in 14 of 15 monitored months |
| Capacity | High band 14.4% of loans: 30.4% default rate, 63.8% of defaults | Top 5%: recall 59.4%; top 10%: 67.7% |
| Rule/baseline | Bureau score only: AUC 0.825 (validation) | Current-DPD rule: recall at 10% = 54.0% |
Credit bands (thresholds 0.0288 / 0.1296): low 53.9% of loans at 0.83% default; medium 31.8% at 6.4%; high 14.4% at 30.4%.
Early-warning tiers: tier 1 (top 2%) precision 72%, 99.6% already late; tiers 2-3 hold 1,068 of the 3,092 positives that were
current at the snapshot. Monitoring: credit risk stable in all six quarters; early warning green in 14 of 15 months.

## 8. Limitations
- Simulated data: learned relationships reflect our assumptions; AUC says nothing about real borrowers.
- Only approved loans are observed; rejected applicants are absent from training (selection bias, quantified only in simulation).
- Constant EAD, LGD and action-cost assumptions drive the bands; capacity shares are assumptions.
- Early-warning tier 1 mostly duplicates what a DPD rule finds; the model's distinct value is in tiers 2-3.
- Partial payments, restructuring, moratoria and collections feedback are not modelled.
- Segment and month-level estimates are noisy (monthly recall at 5% capacity ranged from 52.6% to 66.0%).
- Excluding region/age removes inputs, not necessarily group-level disparities (checked: calibration ratios 0.84-1.29, wide intervals).
- Early-warning requests need pre-computed snapshot features; reason codes exist for the credit model only.

## 9. Future improvements
Per-loan EAD in the bands; reject inference; TreeSHAP reasons for the early-warning model; a feature store and a scheduled
snapshot job; recalibration jobs triggered by the monitoring rules; fairness constraints evaluated on real group labels;
Docker packaging of the API and dashboard; cost-benefit measurement against real recovery data.