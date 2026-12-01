# Simulation Design (all data is SIMULATED)

Every parameter is an assumption in `reference.py` / `simulation.yaml`.

## Pipeline
1. **Population** (`population.py`): customers, vehicles, applications, bureau data, approval decision.
2. **Repayment** (`performance.py`): month-by-month payment simulation, month-end DPD snapshots.
3. **Calibration**: base intercept solved by bisection so the 12m default rate (approved, full window)
   hits `target_default_rate_12m`. Approval rate solved the same way.

## Latent traits (never observable)
- `z` (discipline): drives bureau score and prior delinquency, so bureau is a noisy proxy for it.
- `eps` (frailty): pure unobserved risk.

## Hidden risk score w
w = 0.9(-z) + 0.6 eps + 5.0*max(EMI/income - 0.30, 0) + 3.0*max(LTV - 0.80, 0)
  + 0.30 prior delinquencies + 0.50 prior default + vehicle effect + employment effect
  + state effect + used-vehicle effects + stress interaction (high EMI burden in volatile-income segments).

## Monthly behaviour
P(late) = sigmoid(base + w + macro_t + seasoning(instalment) + persistence if already in arrears).
Late -> cure (pay late) or miss; on-time payers may catch up arrears; write-off after 180 days overdue.
Macro index: AR(1) noise + a mid-2022 shock + a persistent rise from mid-2024 (gives drift for Phase 14).

## Why the target is not trivially recoverable
Defaults come from a stochastic multi-step process, not a formula on features. The hidden traits
(z, eps) are not features; the bureau score recovers only part of z.

## Counterfactuals
Rejected applicants are simulated too, kept in `data/synthetic/_simulation_truth.csv`
(not loaded to PostgreSQL) to measure selection bias in Phase 11.

## Affordability and income
Income is derived, not drawn independently: planned EMI / income ~ Beta (employment-specific mean,
kappa 16.4), lightly shifted by discipline z; income = EMI / ratio (floor Rs 10,000).
This keeps income consistent with vehicle price and keeps EMI <= income. Income is then masked as
missing for ~4-8% of customers. Limitation: real income and loan size are jointly decided by
underwriting rules we do not know.

## Roll dynamics
Month-end DPD is staircase-like: a missed instalment ages ~30 days per month unless cured or caught up.
Cure and catch-up parameters were raised after the first run (1-30 -> 31-60 roll was 80%).

## Known limitations
- Effect sizes are our assumptions; learned relationships reflect them, not real borrowers.
- Full-EMI payments only; no partial payments, restructuring or repossession timing.
- Approval and risk share drivers by design; real approval rules are unknown to us.
- Region/state effects are arbitrary offsets; they exist to practise proxy-variable and fairness analysis.
- A model on this data demonstrates a pipeline, not real-world underwriting accuracy.