# Feature Catalog: Module A (simulated data)

Prediction time = application decision. Only information available then is used.

| Feature | Type | Why it matters | Notes |
|---|---|---|---|
| age_at_application | numeric | Stability / earning horizon | Sensitive-review: test dropping in Phase 12 |
| business_vintage_yrs | numeric | Business continuity of self-employed | Missing for salaried; indicator added |
| bureau_score | numeric | Past repayment behaviour summarised by the bureau | Missing = new to credit |
| is_new_to_credit | flag | Missing bureau is informative | Thin file is not the same as good file |
| active_loans_count | numeric | Existing credit exposure | |
| previous_defaults_count / has_prior_default | numeric / flag | Strongest behavioural signal | Only outcomes known at application date |
| previous_delinquency_count / has_prior_delinquency | numeric / flag | Past late payments | |
| log_monthly_income | numeric | Repayment capacity (log: income is right-skewed) | ~4-8% missing |
| log_principal, log_vehicle_value | numeric | Size of exposure and asset | Absolute size |
| vehicle_age | numeric | Older vehicle: lower collateral value, higher failure risk | Replaces is_new |
| tenure_months | numeric | Longer tenure: more exposure time | Weak effect in EDA |
| ltv | numeric | Leverage: thin equity cushion if the borrower walks away | Weak effect in EDA; down_payment dropped (collinear) |
| emi_to_income | numeric | Cash-flow burden of the new loan | Embeds quoted rate; ablation in Phase 10 |
| dti | numeric | Total obligations including the new EMI | Overlaps emi_to_income |
| employment_type | categorical | Income stability pattern | |
| vehicle_category | categorical | Asset use and cash-flow type (commercial vs personal) | |

Optional groups (off by default): geography (`region`), pricing (`interest_rate_pct`).
Never used: branch_id, branch_name, branch_state, home_state, identifiers, time keys, anything post-disbursement.

# Leakage controls
1. Label view uses only history after disbursement; feature view uses only application-time data.
2. Split by disbursement date; automated audit checks id overlap, period overlap and forbidden columns.
3. Imputer, scaler, encoder are fitted on training rows only (unit-tested).
4. Time columns are never features.
5. Known gap: label maturity. In live use, a model trained at time T can only use loans disbursed
   before T-12 months. We develop retrospectively (purge_months=0); the config supports a purge.