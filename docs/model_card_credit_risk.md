# Model Card: SmartLend Credit Risk (Module A)  [SIMULATED DATA]

## Purpose and use
Decision support for credit officers: ranks applications by 12-month default risk, suggests the depth
of review. Not an automated approve/reject tool. A human decides.

## Target
Any month-end DPD > 90 within 12 months of disbursement (modelling target; not NPA classification).

## Model
Logistic Regression (L2, C=0.03), 19 features: bureau, behaviour, affordability, vehicle, employment.
Excluded: pricing (interest rate), region and all location columns, identifiers, time keys.
Calibrators compared (none, Platt, isotonic); none chosen.

## Data and split (time-based)
Train 16,236 loans (disbursed 2021-01 to 2022-12, default rate 7.18%); validation 6,172 (2023-01 to 2023-09);
test 6,254 (2023-10 to 2024-06, 6.84%).

## Results (test, evaluated once)
AUC 0.873 (95% bootstrap 0.857-0.887), PR-AUC 0.436 (0.384-0.483), KS 0.577, Brier 0.0496,
calibration slope 0.97, ECE 0.007. XGBoost challenger: no significant difference.
Risk bands (cost break-even + 15% review capacity; thresholds 0.0288 / 0.1296):
low 53.9% of loans, 0.83% observed default; medium 31.8%, 6.4%; high 14.4%, 30.4%.

## Fairness and proxy checks (validation set; reports/fairness_by_group_valid.csv)
- Calibration (observed/predicted): 0.84-1.29 across regions, 0.89-1.01 across age bands, 0.84-1.12 across employment
  types; all intervals include 1 (25-217 defaults per group).
- North (1.21) and Central (1.29) are under-predicted, in the direction of the regional effect in the simulator.
  Region is excluded as a feature, so exclusion alone does not remove a group-level effect.
- High-band flag rates: agriculturists 24% and transport operators 24% vs salaried 7% (false-positive rates 18-19%
  vs 5%). Observed default rates differ (10.8%, 9.0% vs 3.4%). The policy output is deeper review, not rejection.
- Age: removing it changes AUC and PR-AUC by 0.0000; recommended removal in v2.
- Region proxy test: features predict region at AUC 0.503 (no information) on simulated data; not evidence for real data.

## Limitations
- Simulated data: learned relationships reflect our assumptions, not real borrowers.
- Only approved loans are observed (selection bias); rejected applicants are absent from training.
- Constant EAD and cost assumptions in the policy; real figures would shift the bands.
- Segment intervals are wide; group metrics need larger samples.
- Excluding region removes the input, not necessarily the disparity (fairness through unawareness).

## Monitoring (Phase 14)
Score and input drift (PSI), calibration by month, segment performance, retraining triggers.