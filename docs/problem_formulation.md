# SmartLend: Problem Formulation
All data is simulated. Not a real Finance system or a compliant underwriting engine.

## 1. Purpose and scope
Decision-support for (A) credit appraisal and (B) post-disbursement monitoring of vehicle loans.
Non-goals: automated approve/reject, pricing, LGD/ECL modelling, regulatory NPA classification,
coercive collection actions.

## 2. Users and decisions
| User | Decision supported | Output |
|---|---|---|
| Credit officer | Level of scrutiny before approval | PD, risk band, top factors, suggested review step |
| Collections/customer service | Whom to contact first | Delinquency probability, priority rank, suggested follow-up |

## 3. Module A: Credit risk
- Unit: one disbursed loan.
- Prediction time: loan application decision date. Features: only data available then.
- Label: 1 if the loan reaches DPD > 90 at any month-end within 12 months of disbursement.
  Modelling target; distinct from operational delinquency and regulatory NPA.
- Population: disbursed loans with a complete 12-month window at the data cutoff.
- Excluded from features: anything after disbursement; repayment history of this loan;
  protected attributes; officer decision fields that embed the outcome.
- Prior loans of the same customer may be used only if their outcome was known at this application date.
- Split: by disbursement month (train earliest, validation next, test latest). Never random.
- Known bias: only approved loans are labelled (selection bias).

## 4. Module B: Early warning
- Unit: one (loan, month-end snapshot).
- Population: active loans with DPD <= 29 at the snapshot.
- Features: only repayment and account information dated <= snapshot.
- Label: 1 if DPD >= 30 on any day in (snapshot, snapshot + horizon].
- Split: by snapshot date; the same loan may appear in several snapshots, so cutoffs are by time.
- Kept separate from Module A: different prediction time, information set and user.

## 5. Open decision
Horizon 30 vs 60 days (see config). Decision: ______ Reason: ______

## 6. Metrics
A: PR-AUC, ROC-AUC, Gini, KS, recall at review capacity, Brier score, calibration curve.
B: PR-AUC, recall and precision at top-K% capacity, segment/vintage performance.
Accuracy is reported but never used for selection.

## 7. Risks
Synthetic-data circularity, leakage, class imbalance, proxy variables (region, branch), drift.

## 8. Limitations
Simulated relationships reflect our assumptions, not real borrower behaviour.