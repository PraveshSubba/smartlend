"""Constants shared by the dashboard pages. No business logic lives here."""

RUPEE = "\u20b9"

DISCLAIMER = ("All data and models are SIMULATED. Outputs are decision support for human credit and collections "
              "teams, not approvals, rejections or collection actions.")

EMPLOYMENT_TYPES = ["salaried", "self_employed_business", "self_employed_professional",
                    "transport_operator", "agriculturist"]
VEHICLE_CATEGORIES = ["passenger_car", "suv_muv", "light_commercial", "heavy_commercial", "bus", "tractor",
                      "construction_equipment", "three_wheeler"]

BAND_STYLE = {"low": "success", "medium": "warning", "high": "error"}

# Fields of the early-warning API request (besides loan_ref and disbursement_date), by type.
EW_INT_FIELDS = {"dpd", "dpd_lag1", "dpd_lag2", "dpd_lag3", "max_dpd_3m", "max_dpd_6m", "months_in_arrears_6m",
                 "months_30plus_to_date", "n_recent", "late_6", "n_due_all", "n_unpaid_overdue", "n_ontime_all",
                 "loan_age_months", "tenure_months", "bureau_score", "previous_delinquency_count"}
EW_FLOAT_FIELDS = {"avg_days_late_6", "max_days_late_6", "outstanding_principal", "principal_amount",
                   "emi_to_income"}
EW_API_FIELDS = sorted(EW_INT_FIELDS | EW_FLOAT_FIELDS) + ["vehicle_category"]

TIER_ORDER = ["tier_1", "tier_2", "tier_3", "none"]
TIER_LABEL = {"tier_1": "Tier 1", "tier_2": "Tier 2", "tier_3": "Tier 3", "none": "No tier"}