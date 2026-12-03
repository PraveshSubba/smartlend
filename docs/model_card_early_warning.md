# Model Card: SmartLend Early Warning (Module B)  [SIMULATED DATA]
Prioritisation tool for human collections teams; never triggers coercive
action or escalation on its own.

## Target and population
One row per active loan per month-end snapshot with DPD <= 29. Label: DPD reaches 30+ on any day within
the next 60 days (an instalment unpaid 30 days after its due date). Positives are about 3% of rows;
about half of all positives are accounts that were current (DPD 0) at the snapshot.

## Model and data
XGBoost (depth 3, 150 trees, learning rate 0.1), 23 features: repayment behaviour to date, account
age/outstanding, bureau score, prior delinquency, EMI-to-income, vehicle category. No calibrator needed.
Selected over logistic regression by a pre-registered rule (loan-clustered bootstrap interval of the PR-AUC
difference entirely above 0): +0.0105 PR-AUC, interval +0.0051 to +0.0159 (validation).
Splits by date with at least 60 days between periods: train 2021-01 to 2023-10 (358,586 rows),
validation 2024-01 to 2024-06 (128,571), test 2024-08 to 2025-04 (208,651; 6,251 positives).

## Test results (evaluated once)
AUC 0.882 (0.878-0.887), PR-AUC 0.524 (0.515-0.536), Brier 0.0183.
Versus the "rank by current DPD" rule: +0.134 AUC (0.127-0.141), +0.074 PR-AUC (0.068-0.081).
Within groups: AUC 0.769 for current accounts (rule: 0.496), 0.699 for already-late accounts (rule: 0.658).
Capacity (top share of accounts per month): recall 48.1% / 59.4% / 67.7% and precision 72.1% / 35.6% / 20.3%
at 2% / 5% / 10%. Calibration: mean predicted 2.75% vs 3.00% observed, slope 0.962.
Monthly recall@5% ranged 52.6% to 66.0%.

## Prioritisation tiers (rank-based per month; configs/ew_policy.yaml)
tier_1 top 2%: priority outreach and payment-difficulty assessment (precision 72%, 99.6% already late).
tier_2 next 3%: customer-service follow-up (precision 11%). tier_3 next 5%: automated reminder (precision 5%).
Tier 1 plus DPD >= 15 is flagged for HUMAN review of a field visit; the model never schedules one.

## Limitations
- Simulated data; effect sizes are our assumptions. Real repayment data has partial payments,
  restructuring, moratoria and collections feedback loops (contact changes the outcome) that we do not model.
- Tier 1 largely duplicates what a DPD rule finds; the model's distinct value is tiers 2-3.
- Calibration under-predicts slightly in the test months (drift); monitoring and recalibration are in Phase 14.
- Positives are rare, so month-level recall is noisy (+/- 7 points).
- Contact and cost effectiveness of each action is not modelled; capacity shares are assumptions.