-- Data quality checks. Every row in the first result should show violations = 0.
SELECT 'loan principal exceeds vehicle value' AS check_name, COUNT(*) AS violations
FROM lending.loans l
JOIN lending.loan_applications a ON a.application_id = l.application_id
JOIN lending.vehicles v ON v.vehicle_id = a.vehicle_id
WHERE l.principal_amount > v.vehicle_value
UNION ALL
SELECT 'payment before disbursement', COUNT(*)
FROM lending.repayments r JOIN lending.loans l ON l.loan_id = r.loan_id
WHERE r.payment_date < l.disbursement_date
UNION ALL
SELECT 'payment after data cutoff', COUNT(*)
FROM lending.repayments
WHERE payment_date > (SELECT MAX(as_of_date) FROM lending.loan_status_history)
UNION ALL
SELECT 'outstanding principal exceeds loan principal', COUNT(*)
FROM lending.loan_status_history h JOIN lending.loans l ON l.loan_id = h.loan_id
WHERE h.outstanding_principal > l.principal_amount
UNION ALL
SELECT 'status / closure_date inconsistent', COUNT(*)
FROM lending.loans
WHERE (loan_status = 'active' AND closure_date IS NOT NULL)
   OR (loan_status IN ('closed', 'written_off') AND closure_date IS NULL)
UNION ALL
SELECT 'loan status differs from latest history row', COUNT(*)
FROM lending.loans l
JOIN LATERAL (SELECT h.loan_status FROM lending.loan_status_history h
              WHERE h.loan_id = l.loan_id ORDER BY h.as_of_date DESC LIMIT 1) h ON TRUE
WHERE h.loan_status <> l.loan_status
UNION ALL
SELECT 'approved application without loan', COUNT(*)
FROM lending.loan_applications a LEFT JOIN lending.loans l ON l.application_id = a.application_id
WHERE a.decision = 'approved' AND l.loan_id IS NULL
UNION ALL
SELECT 'rejected application with a loan', COUNT(*)
FROM lending.loan_applications a JOIN lending.loans l ON l.application_id = a.application_id
WHERE a.decision = 'rejected'
UNION ALL
SELECT 'schedule rows <> tenure', COUNT(*)
FROM (SELECT l.loan_id
      FROM lending.loans l
      LEFT JOIN lending.repayment_schedules s ON s.loan_id = l.loan_id
      GROUP BY l.loan_id, l.tenure_months
      HAVING COUNT(s.schedule_id) <> l.tenure_months) x
UNION ALL
SELECT 'schedule EMI differs from loan EMI', COUNT(*)
FROM lending.repayment_schedules s JOIN lending.loans l ON l.loan_id = s.loan_id
WHERE s.emi_due <> l.emi_amount
UNION ALL
SELECT 'dpd / bucket mismatch', COUNT(*)
FROM lending.loan_status_history
WHERE NOT ((dpd_bucket = '0' AND dpd = 0)
        OR (dpd_bucket = '1-30' AND dpd BETWEEN 1 AND 30)
        OR (dpd_bucket = '31-60' AND dpd BETWEEN 31 AND 60)
        OR (dpd_bucket = '61-90' AND dpd BETWEEN 61 AND 90)
        OR (dpd_bucket = '90+' AND dpd > 90))
UNION ALL
SELECT 'duplicate customers (same dob, state, income)', COUNT(*)
FROM (SELECT 1 FROM lending.customers
      WHERE monthly_income IS NOT NULL
      GROUP BY date_of_birth, home_state, monthly_income, employment_type
      HAVING COUNT(*) > 1) d;

-- Informational: expected missingness and plausibility (not errors)
SELECT 'income missing %' AS metric,
       ROUND(100.0 * COUNT(*) FILTER (WHERE monthly_income IS NULL) / COUNT(*), 2) AS value
FROM lending.customers
UNION ALL
SELECT 'business vintage missing % (non-salaried)',
       ROUND(100.0 * COUNT(*) FILTER (WHERE business_vintage_yrs IS NULL) / COUNT(*), 2)
FROM lending.customers WHERE employment_type <> 'salaried'
UNION ALL
SELECT 'bureau score missing % (new to credit)',
       ROUND(100.0 * COUNT(*) FILTER (WHERE bureau_score IS NULL) / COUNT(*), 2)
FROM lending.credit_assessments
UNION ALL
SELECT 'loans with EMI > observed monthly income',
       COUNT(*)
FROM lending.loans l
JOIN lending.loan_applications a ON a.application_id = l.application_id
JOIN lending.customers c ON c.customer_id = a.customer_id
WHERE c.monthly_income IS NOT NULL AND l.emi_amount > c.monthly_income;

-- Cross-check: SQL label rate must equal the Python generator's rate (about 7.0%)
SELECT COUNT(*) AS loans_full_window,
       ROUND(100.0 * AVG(defaulted_12m::int), 2) AS default_rate_pct
FROM lending.v_loan_12m_label;