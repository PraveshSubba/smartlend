# SmartLend: Vehicle Loan Credit Risk and Early Warning Platform

**All data is simulated. This is a learning and portfolio project.**

Two separate models support human decisions at an Indian NBFC-style vehicle lender:

| | Module A: Credit risk | Module B: Early warning |
|---|---|---|
| Question | How risky is this application? | Which active accounts will slip? |
| Prediction time | Application decision | Any month-end after disbursement |
| Target | Any month-end DPD > 90 within 12 months (modelling target, not NPA) | DPD reaches 30+ within 60 days (accounts at 0-29 DPD) |
| Output | Probability, band (low/medium/high), SHAP reasons, suggested review step | Probability, collections tier, recommended follow-up |
| Final model | Logistic regression (L2) | XGBoost |

## Architecture

```
Faker/NumPy simulator -> PostgreSQL (10 tables) -> SQL analytics + data-quality checks
        -> feature modules + leakage audits -> models, calibration, SHAP, monitoring
        -> FastAPI (all scoring logic in src/smartlend/serving) -> Streamlit dashboard (calls the API)
```

## Quick start (Windows, Python 3.13, Docker)

```bat
git clone <your-repo-url> smartlend && cd smartlend
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env          REM then set a password in .env
docker compose --env-file .env up -d
```

## Pipeline order (every step is a script in `scripts/`)

```bat
python scripts\init_db.py --reset          REM schema, label view, analytics base view
python scripts\generate_data.py            REM simulated CSVs in data\synthetic
python scripts\load_data.py                REM load into PostgreSQL
python scripts\run_eda.py                  REM statistics, charts in reports\
python scripts\build_credit_dataset.py     REM leakage-audited train/valid/test (Module A)
python scripts\train_credit_baseline.py
python scripts\train_credit_models.py
python scripts\calibrate_credit_model.py   REM calibrators and risk bands, frozen before test
python scripts\evaluate_credit_test.py     REM RUN ONCE: sealed test evaluation
python scripts\run_explainability.py
python scripts\build_ew_snapshots.py       REM ~2 minutes (SQL)
python scripts\build_ew_dataset.py
python scripts\train_ew_baseline.py
python scripts\train_ew_models.py
python scripts\evaluate_ew_test.py         REM RUN ONCE
python scripts\run_monitoring.py --module credit
python scripts\run_monitoring.py --module ew
```

Run the services (two terminals):

```bat
python scripts\run_api.py                  REM http://127.0.0.1:8000/docs
streamlit run dashboard\app.py             REM http://localhost:8501
python scripts\verify_all.py               REM unit + integration tests, import checks
```

## Results (simulated data; test sets evaluated exactly once)

| | Module A (credit) | Module B (early warning) |
|---|---|---|
| Test AUC | 0.873 (95% CI 0.857-0.887) | 0.882 (0.878-0.887) |
| Test PR-AUC | 0.436 (0.384-0.483) | 0.524 (0.515-0.536) |
| Calibration | slope 0.97, ECE 0.007 | mean predicted 2.75% vs 3.00% observed |
| Capacity view | High band = 14.4% of loans, 30.4% default rate, holds 64% of defaults | Top 5% / 10% of accounts per month: recall 59.4% / 67.7% |
| Baseline to beat | Bureau score alone (validation AUC 0.825) | "Rank by current DPD": +0.134 AUC, +0.074 PR-AUC |

Module B's value over a DPD rule sits in accounts that were still current at the snapshot (AUC 0.769 vs 0.496 for
the rule). XGBoost did not beat logistic regression for Module A (difference within noise), so the simpler,
explainable model was kept.

## Repository layout

```
configs/   label definitions, simulation, features, policies, monitoring, API settings
sql/       schema, views, data-quality checks, analytics, early-warning snapshot template
src/smartlend/   data_generation, database, features, models, evaluation, explainability,
                 monitoring, serving (single source of scoring logic), dashboard_support
api/       FastAPI routes and Pydantic schemas (thin HTTP layer)
dashboard/ Streamlit app and four pages (no business logic)
scripts/   one command per pipeline step
tests/     unit, database, artifact-consistency and API-parity tests
docs/      problem formulation, ER diagram, simulation design, feature catalog, model cards,
           monitoring plan, project defence document
reports/   generated tables and figures
```

## Design choices worth knowing

- **Time-based splits** with a gap at least as long as the label horizon; automated leakage audits.
- **Preprocessing fitted on training data only**, inside scikit-learn pipelines.
- **Both test sets are sealed**: scripts refuse a second run. Selection rules were fixed before looking at test data.
- **Risk bands** come from a cost break-even rule plus review capacity, not round numbers.
- **Prioritisation, not punishment**: the early-warning model never triggers escalation or field visits by itself.
- **Region, age, interest rate and branch are not model inputs**; effects of exclusion are measured in `docs/`.

## Limitations

Simulated data (effects are assumptions); only approved loans are observed (selection bias); cost and capacity
figures are assumptions; segment samples are small; early-warning requests need pre-computed snapshot features
(a feature store would supply them in production); PSI thresholds are conventions. See `docs/project_defence.md`.

## References

Regulatory and business context was checked against RBI and Sundaram Finance public documents (RBI NBFC
income-recognition, asset-classification and provisioning directions; Sundaram Finance annual reports). Check the
current text and effective dates before relying on them. Our targets are modelling definitions, not regulatory
NPA classification.