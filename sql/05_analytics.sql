-- ANALYTICAL measures for exploration. Not regulatory reporting (GNPA/NNPA/provisioning differ).

-- Q1. Portfolio summary at the latest snapshot (active book; written-off excluded from PAR)
WITH latest AS (SELECT MAX(as_of_date) AS d FROM lending.loan_status_history),
     snap AS (SELECT h.* FROM lending.loan_status_history h JOIN latest ON h.as_of_date = latest.d)
SELECT (SELECT COUNT(*) FROM lending.loans) AS total_loans,
       (SELECT ROUND(SUM(principal_amount) / 10000000.0, 2) FROM lending.loans) AS disbursed_cr,
       COUNT(*) FILTER (WHERE loan_status = 'active') AS active_loans,
       ROUND(SUM(outstanding_principal) FILTER (WHERE loan_status = 'active') / 10000000.0, 2) AS outstanding_cr,
       ROUND(100.0 * SUM(outstanding_principal) FILTER (WHERE loan_status = 'active' AND dpd > 30)
             / NULLIF(SUM(outstanding_principal) FILTER (WHERE loan_status = 'active'), 0), 2) AS par30_pct,
       ROUND(100.0 * SUM(outstanding_principal) FILTER (WHERE loan_status = 'active' AND dpd > 90)
             / NULLIF(SUM(outstanding_principal) FILTER (WHERE loan_status = 'active'), 0), 2) AS par90_pct,
       (SELECT COUNT(*) FROM lending.loans WHERE loan_status = 'written_off') AS written_off_loans
FROM snap;

-- Q2. 12-month default rate by bureau score band
SELECT CASE WHEN ca.bureau_score IS NULL THEN '0 new_to_credit'
            WHEN ca.bureau_score < 650 THEN '1 <650'
            WHEN ca.bureau_score < 700 THEN '2 650-699'
            WHEN ca.bureau_score < 750 THEN '3 700-749'
            ELSE '4 750+' END AS bureau_band,
       COUNT(*) AS loans,
       ROUND(100.0 * AVG(v.defaulted_12m::int), 2) AS default_rate_pct
FROM lending.v_loan_12m_label v
JOIN lending.credit_assessments ca ON ca.application_id = v.application_id
GROUP BY 1 ORDER BY 1;

-- Q3. By vehicle category
SELECT vh.vehicle_category, COUNT(*) AS loans,
       ROUND(100.0 * AVG(v.defaulted_12m::int), 2) AS default_rate_pct
FROM lending.v_loan_12m_label v
JOIN lending.loan_applications a ON a.application_id = v.application_id
JOIN lending.vehicles vh ON vh.vehicle_id = a.vehicle_id
GROUP BY 1 ORDER BY default_rate_pct DESC;

-- Q4. By LTV band
SELECT CASE WHEN l.principal_amount / vh.vehicle_value < 0.70 THEN '1 <70%'
            WHEN l.principal_amount / vh.vehicle_value < 0.80 THEN '2 70-80%'
            WHEN l.principal_amount / vh.vehicle_value < 0.90 THEN '3 80-90%'
            ELSE '4 90%+' END AS ltv_band,
       COUNT(*) AS loans,
       ROUND(100.0 * AVG(v.defaulted_12m::int), 2) AS default_rate_pct
FROM lending.v_loan_12m_label v
JOIN lending.loans l ON l.loan_id = v.loan_id
JOIN lending.loan_applications a ON a.application_id = v.application_id
JOIN lending.vehicles vh ON vh.vehicle_id = a.vehicle_id
GROUP BY 1 ORDER BY 1;

-- Q5. By EMI-to-income band (observed income)
SELECT CASE WHEN c.monthly_income IS NULL THEN '0 income missing'
            WHEN l.emi_amount / c.monthly_income < 0.25 THEN '1 <25%'
            WHEN l.emi_amount / c.monthly_income < 0.35 THEN '2 25-35%'
            WHEN l.emi_amount / c.monthly_income < 0.45 THEN '3 35-45%'
            ELSE '4 45%+' END AS emi_to_income_band,
       COUNT(*) AS loans,
       ROUND(100.0 * AVG(v.defaulted_12m::int), 2) AS default_rate_pct
FROM lending.v_loan_12m_label v
JOIN lending.loans l ON l.loan_id = v.loan_id
JOIN lending.loan_applications a ON a.application_id = v.application_id
JOIN lending.customers c ON c.customer_id = a.customer_id
GROUP BY 1 ORDER BY 1;

-- Q6. Vintage analysis: % of each quarterly cohort that has hit 90+ DPD by months-on-book
WITH first_bad AS (
    SELECT h.loan_id,
           MIN((EXTRACT(YEAR FROM age(h.as_of_date, l.disbursement_date)) * 12
              + EXTRACT(MONTH FROM age(h.as_of_date, l.disbursement_date)))::int) AS mob
    FROM lending.loan_status_history h
    JOIN lending.loans l ON l.loan_id = h.loan_id
    WHERE h.dpd > 90
    GROUP BY h.loan_id
)
SELECT DATE_TRUNC('quarter', v.disbursement_date)::date AS vintage_qtr,
       COUNT(*) AS loans,
       ROUND(100.0 * COUNT(*) FILTER (WHERE fb.mob <= 3)  / COUNT(*), 2) AS pct_by_mob3,
       ROUND(100.0 * COUNT(*) FILTER (WHERE fb.mob <= 6)  / COUNT(*), 2) AS pct_by_mob6,
       ROUND(100.0 * COUNT(*) FILTER (WHERE fb.mob <= 9)  / COUNT(*), 2) AS pct_by_mob9,
       ROUND(100.0 * COUNT(*) FILTER (WHERE fb.mob <= 12) / COUNT(*), 2) AS pct_by_mob12
FROM lending.v_loan_12m_label v
LEFT JOIN first_bad fb ON fb.loan_id = v.loan_id
GROUP BY 1 ORDER BY 1;

-- Q7. Monthly delinquency trend with month-on-month change (window function)
WITH m AS (
    SELECT as_of_date,
           COUNT(*) FILTER (WHERE loan_status = 'active') AS active_loans,
           SUM(outstanding_principal) FILTER (WHERE loan_status = 'active') AS os_active,
           SUM(outstanding_principal) FILTER (WHERE loan_status = 'active' AND dpd > 30) AS os_30,
           SUM(outstanding_principal) FILTER (WHERE loan_status = 'active' AND dpd > 90) AS os_90
    FROM lending.loan_status_history
    GROUP BY as_of_date
)
SELECT as_of_date, active_loans,
       ROUND(os_active / 10000000.0, 2) AS outstanding_cr,
       ROUND(100.0 * os_30 / NULLIF(os_active, 0), 2) AS par30_pct,
       ROUND(100.0 * os_90 / NULLIF(os_active, 0), 2) AS par90_pct,
       ROUND(100.0 * os_30 / NULLIF(os_active, 0)
             - LAG(100.0 * os_30 / NULLIF(os_active, 0)) OVER (ORDER BY as_of_date), 2) AS par30_change
FROM m ORDER BY as_of_date;

-- Q8. Branch performance, ranked within region (branches with >= 100 labelled loans)
WITH b AS (
    SELECT br.branch_id, br.branch_name, br.region, COUNT(*) AS loans,
           AVG(v.defaulted_12m::int) AS dr
    FROM lending.v_loan_12m_label v
    JOIN lending.loan_applications a ON a.application_id = v.application_id
    JOIN lending.branches br ON br.branch_id = a.branch_id
    GROUP BY br.branch_id, br.branch_name, br.region
    HAVING COUNT(*) >= 100
)
SELECT region, branch_name, loans, ROUND(100 * dr, 2) AS default_rate_pct,
       RANK() OVER (PARTITION BY region ORDER BY dr DESC) AS rank_in_region
FROM b ORDER BY region, rank_in_region;

-- Q9. Roll rates: where do accounts in each DPD bucket go next month?
WITH s AS (
    SELECT loan_id, as_of_date, dpd_bucket, loan_status,
           LEAD(dpd_bucket)  OVER (PARTITION BY loan_id ORDER BY as_of_date) AS next_bucket,
           LEAD(loan_status) OVER (PARTITION BY loan_id ORDER BY as_of_date) AS next_status
    FROM lending.loan_status_history
), t AS (
    SELECT dpd_bucket AS from_bucket,
           CASE WHEN next_status IN ('closed', 'written_off') THEN next_status ELSE next_bucket END AS next_state
    FROM s
    WHERE loan_status = 'active'
      AND as_of_date < (SELECT MAX(as_of_date) FROM lending.loan_status_history)
)
SELECT from_bucket, next_state, COUNT(*) AS n,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY from_bucket), 1) AS pct_of_bucket
FROM t GROUP BY from_bucket, next_state ORDER BY from_bucket, next_state;

-- Q10. Monthly disbursement with running total
WITH m AS (
    SELECT DATE_TRUNC('month', disbursement_date)::date AS month,
           COUNT(*) AS loans,
           SUM(principal_amount) / 10000000.0 AS disbursed_cr
    FROM lending.loans
    GROUP BY 1
)
SELECT month, loans, ROUND(disbursed_cr, 2) AS disbursed_cr,
       ROUND(SUM(disbursed_cr) OVER (ORDER BY month), 2) AS cumulative_cr
FROM m ORDER BY month;