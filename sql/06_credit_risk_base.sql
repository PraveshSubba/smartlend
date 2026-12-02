-- Analytical base table for Module A. Features known at application/approval + the 12m label.
CREATE OR REPLACE VIEW lending.v_credit_risk_base AS
SELECT
    v.loan_id, v.application_id, v.disbursement_date, v.defaulted_12m,
    a.application_date,
    DATE_PART('year', AGE(a.application_date, c.date_of_birth))::int         AS age_at_application,
    c.employment_type, c.business_category,
    c.monthly_income::float8                                                 AS monthly_income,
    c.business_vintage_yrs::float8                                           AS business_vintage_yrs,
    c.home_state,
    vh.vehicle_category, vh.is_new,
    vh.vehicle_value::float8                                                 AS vehicle_value,
    (EXTRACT(YEAR FROM a.application_date)::int - vh.manufacture_year)       AS vehicle_age,
    l.principal_amount::float8                                               AS principal_amount,
    a.down_payment::float8                                                   AS down_payment,
    l.tenure_months,
    l.interest_rate_pct::float8                                              AS interest_rate_pct,  -- risk-priced: leakage-adjacent, review in Phase 8
    l.emi_amount::float8                                                     AS emi_amount,
    (l.principal_amount / vh.vehicle_value)::float8                          AS ltv,
    (l.emi_amount / NULLIF(c.monthly_income, 0))::float8                     AS emi_to_income,
    ((l.emi_amount + ca.existing_monthly_obligations)
         / NULLIF(c.monthly_income, 0))::float8                              AS dti,
    ca.bureau_score, ca.active_loans_count,
    ca.existing_monthly_obligations::float8                                  AS existing_monthly_obligations,
    ca.previous_defaults_count, ca.previous_delinquency_count,
    br.branch_id, br.branch_name, br.state AS branch_state, br.region
FROM lending.v_loan_12m_label v
JOIN lending.loans l              ON l.loan_id = v.loan_id
JOIN lending.loan_applications a  ON a.application_id = v.application_id
JOIN lending.customers c          ON c.customer_id = a.customer_id
JOIN lending.vehicles vh          ON vh.vehicle_id = a.vehicle_id
JOIN lending.credit_assessments ca ON ca.application_id = a.application_id
JOIN lending.branches br          ON br.branch_id = a.branch_id;