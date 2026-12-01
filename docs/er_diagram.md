# SmartLend ER Diagram (simulated data)

```mermaid
erDiagram
    BRANCHES ||--o{ LOAN_APPLICATIONS : receives
    CUSTOMERS ||--o{ LOAN_APPLICATIONS : submits
    VEHICLES ||--o{ LOAN_APPLICATIONS : finances
    LOAN_APPLICATIONS ||--o| CREDIT_ASSESSMENTS : "assessed by"
    LOAN_APPLICATIONS ||--o| LOANS : "becomes (if approved)"
    LOANS ||--o{ REPAYMENT_SCHEDULES : has
    LOANS ||--o{ REPAYMENTS : receives
    REPAYMENT_SCHEDULES ||--o{ REPAYMENTS : "settled by"
    LOANS ||--o{ LOAN_STATUS_HISTORY : "monthly snapshots"
    LOAN_APPLICATIONS ||--o{ RISK_PREDICTIONS : "Module A scores"
    LOANS ||--o{ RISK_PREDICTIONS : "Module B scores"
```