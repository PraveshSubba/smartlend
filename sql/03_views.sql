-- One definition of the Module A label, reused by every analysis.
-- Label: any month-end DPD > 90 within 365 days of disbursement.
-- Population: loans with a full 365-day window before the data cutoff (right-censored loans excluded).
CREATE OR REPLACE VIEW lending.v_loan_12m_label AS
WITH cutoff AS (SELECT MAX(as_of_date) AS d FROM lending.loan_status_history)
SELECT l.loan_id,
       l.application_id,
       l.disbursement_date,
       EXISTS (
           SELECT 1
           FROM lending.loan_status_history h
           WHERE h.loan_id = l.loan_id
             AND h.dpd > 90
             AND h.as_of_date <= l.disbursement_date + 365
       ) AS defaulted_12m
FROM lending.loans l
CROSS JOIN cutoff c
WHERE l.disbursement_date + 365 <= c.d;