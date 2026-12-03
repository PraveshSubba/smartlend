# Monitoring Plan (simulated data; thresholds are convention)

| Monitor | Credit risk (Module A) | Early warning (Module B) |
|---|---|---|
| Window | disbursement quarter | snapshot month |
| Reference | training split | training split |
| Inputs | PSI per feature, missingness included | same; loan_age, remaining_instalments and outstanding_ratio are structural (book seasoning), reported but not alerting |
| Score | PSI of predicted PD | same |
| Outcome | default rate by cohort (labels mature after 12 months) | positive rate by month (labels mature after 60 days) |
| Calibration | observed vs predicted; flag only if the Wilson interval excludes the prediction AND ratio is outside 0.85-1.15 | same |
| Ranking | AUC vs validation AUC; evaluated only with 100+ positives; flag if drop > 0.03 | same |
| Segments | region, employment: AUC and calibration over the last 3 periods | same |
| Challenger | logistic vs XGBoost AUC by period | XGBoost champion vs logistic |

PSI reading: < 0.10 stable, 0.10-0.25 moderate, > 0.25 large. Convention only; compare with the noise floor printed by the script.

Actions (a persistent flag = 2 consecutive periods):
- Calibration only -> recalibrate (Platt) on a recent labelled window, then re-check the risk bands.
- Ranking degraded -> retrain review on newer data with a fresh holdout.
- Score or feature shift only -> investigate data pipeline and population change first.

Champion-challenger promotion: challenger must beat the champion on a pooled recent window with a
loan-clustered bootstrap interval for the PR-AUC difference entirely above 0, and pass the leakage audit.
Not automated here.

Limitations: monitoring windows reuse validation/test periods, so results are descriptive; credit monitoring
on real data would run input and score drift on new applications before labels mature; segment samples are
small; PSI thresholds are conventions.