-- Early-warning snapshot table. Features use only data dated <= as_of_date.
-- Label: any instalment crossing {dpd_threshold} DPD within ({horizon_days} days after as_of_date].
-- Assumption: one payment row per scheduled instalment (true for this simulation).
DROP TABLE IF EXISTS lending.ew_snapshots;

CREATE TABLE lending.ew_snapshots AS
WITH cutoff AS (
    SELECT MAX(as_of_date) AS d FROM lending.loan_status_history
),
hist AS (
    SELECT h.loan_id, h.as_of_date, h.dpd, h.outstanding_principal, h.loan_status,
           LAG(h.dpd, 1) OVER w AS dpd_lag1,
           LAG(h.dpd, 2) OVER w AS dpd_lag2,
           LAG(h.dpd, 3) OVER w AS dpd_lag3,
           MAX(h.dpd) OVER (w ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS max_dpd_3m,
           MAX(h.dpd) OVER (w ROWS BETWEEN 5 PRECEDING AND CURRENT ROW) AS max_dpd_6m,
           SUM((h.dpd > 0)::int) OVER (w ROWS BETWEEN 5 PRECEDING AND CURRENT ROW) AS months_in_arrears_6m,
           SUM((h.dpd >= {dpd_threshold})::int)
               OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS months_30plus_to_date
    FROM lending.loan_status_history h
    WINDOW w AS (PARTITION BY h.loan_id ORDER BY h.as_of_date)
),
pop AS (
    SELECT h.loan_id, h.as_of_date, h.dpd, h.dpd_lag1, h.dpd_lag2, h.dpd_lag3,
           h.max_dpd_3m, h.max_dpd_6m, h.months_in_arrears_6m, h.months_30plus_to_date,
           h.outstanding_principal::float8 AS outstanding_principal,
           l.principal_amount::float8 AS principal_amount,
           l.emi_amount::float8 AS emi_amount,
           l.tenure_months, l.disbursement_date, l.application_id,
           (EXTRACT(YEAR FROM AGE(h.as_of_date, l.disbursement_date)) * 12
            + EXTRACT(MONTH FROM AGE(h.as_of_date, l.disbursement_date)))::int AS loan_age_months
    FROM hist h
    JOIN lending.loans l ON l.loan_id = h.loan_id
    CROSS JOIN cutoff c
    WHERE h.loan_status = 'active'
      AND h.dpd <= {eligible_dpd_max}
      AND h.as_of_date + {horizon_days} <= c.d
)
SELECT p.loan_id, p.as_of_date, p.dpd, p.dpd_lag1, p.dpd_lag2, p.dpd_lag3,
       p.max_dpd_3m, p.max_dpd_6m, p.months_in_arrears_6m, p.months_30plus_to_date,
       p.outstanding_principal, p.principal_amount, p.tenure_months, p.loan_age_months,
       p.disbursement_date,
       b.n_recent, b.late_6, b.avg_days_late_6, b.max_days_late_6,
       q.n_due_all, q.n_unpaid_overdue, q.n_ontime_all,
       ca.bureau_score, ca.previous_delinquency_count,
       (p.emi_amount / NULLIF(c2.monthly_income, 0))::float8 AS emi_to_income,
       v.vehicle_category, c2.employment_type, br.region,
       EXISTS (
           SELECT 1
           FROM lending.repayment_schedules s
           LEFT JOIN lending.repayments r ON r.schedule_id = s.schedule_id
           WHERE s.loan_id = p.loan_id
             AND s.due_date + {dpd_threshold} > p.as_of_date
             AND s.due_date + {dpd_threshold} <= p.as_of_date + {horizon_days}
             AND (r.payment_id IS NULL OR r.payment_date > s.due_date + {dpd_threshold})
       ) AS reaches_30dpd_60d
FROM pop p
LEFT JOIN LATERAL (
    -- last 6 instalments due before the snapshot; payments after the snapshot are treated as unpaid
    SELECT COUNT(*) AS n_recent,
           COUNT(*) FILTER (WHERE d.days_late > 0) AS late_6,
           AVG(GREATEST(d.days_late, 0))::float8 AS avg_days_late_6,
           MAX(GREATEST(d.days_late, 0)) AS max_days_late_6
    FROM (
        SELECT (CASE WHEN r.payment_date IS NOT NULL AND r.payment_date <= p.as_of_date
                     THEN r.payment_date ELSE p.as_of_date END) - s.due_date AS days_late
        FROM lending.repayment_schedules s
        LEFT JOIN lending.repayments r ON r.schedule_id = s.schedule_id
        WHERE s.loan_id = p.loan_id AND s.due_date < p.as_of_date
        ORDER BY s.instalment_no DESC
        LIMIT 6
    ) d
) b ON TRUE
LEFT JOIN LATERAL (
    -- lifetime payment record up to the snapshot
    SELECT COUNT(*) AS n_due_all,
           COUNT(*) FILTER (WHERE NOT (r.payment_date IS NOT NULL AND r.payment_date <= p.as_of_date))
               AS n_unpaid_overdue,
           COUNT(*) FILTER (WHERE r.payment_date IS NOT NULL AND r.payment_date <= p.as_of_date
                              AND r.payment_date <= s.due_date) AS n_ontime_all
    FROM lending.repayment_schedules s
    LEFT JOIN lending.repayments r ON r.schedule_id = s.schedule_id
    WHERE s.loan_id = p.loan_id AND s.due_date < p.as_of_date
) q ON TRUE
JOIN lending.loan_applications a ON a.application_id = p.application_id
JOIN lending.customers c2 ON c2.customer_id = a.customer_id
JOIN lending.vehicles v ON v.vehicle_id = a.vehicle_id
JOIN lending.credit_assessments ca ON ca.application_id = a.application_id
JOIN lending.branches br ON br.branch_id = a.branch_id;

CREATE INDEX ix_ew_asof ON lending.ew_snapshots (as_of_date);