SELECT 'customers' AS t, COUNT(*) FROM lending.customers
UNION ALL SELECT 'loan_applications', COUNT(*) FROM lending.loan_applications
UNION ALL SELECT 'loans', COUNT(*) FROM lending.loans
UNION ALL SELECT 'repayment_schedules', COUNT(*) FROM lending.repayment_schedules
UNION ALL SELECT 'repayments', COUNT(*) FROM lending.repayments
UNION ALL SELECT 'loan_status_history', COUNT(*) FROM lending.loan_status_history;

SELECT ROUND(100.0 * COUNT(*) FILTER (WHERE decision = 'approved') / COUNT(*), 1) AS approval_pct
FROM lending.loan_applications;

-- expect 0: payments dated before disbursement
SELECT COUNT(*) AS bad_payments
FROM lending.repayments r JOIN lending.loans l USING (loan_id)
WHERE r.payment_date < l.disbursement_date;

-- expect small (rounding only): schedule principal vs loan principal
SELECT ROUND(MAX(ABS(l.principal_amount - s.p)), 2) AS max_principal_diff
FROM lending.loans l
JOIN (SELECT loan_id, SUM(principal_due) AS p FROM lending.repayment_schedules GROUP BY loan_id) s USING (loan_id);

SELECT loan_status, COUNT(*) FROM lending.loans GROUP BY 1 ORDER BY 2 DESC;

SELECT dpd_bucket, COUNT(*) FROM lending.loan_status_history GROUP BY 1 ORDER BY 1;