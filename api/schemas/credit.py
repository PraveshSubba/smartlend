from typing import Literal

from pydantic import Field, model_validator

from api.schemas.common import ApiModel, ModelRef, RequestModel

EmploymentType = Literal["salaried", "self_employed_business", "self_employed_professional",
                         "transport_operator", "agriculturist"]
VehicleCategory = Literal["passenger_car", "suv_muv", "light_commercial", "heavy_commercial", "bus",
                          "tractor", "construction_equipment", "three_wheeler"]


class CreditApplication(RequestModel):
    application_ref: str | None = Field(None, max_length=64, description="Your reference, echoed back")
    age_at_application: int = Field(ge=18, le=100)
    employment_type: EmploymentType
    business_vintage_yrs: float | None = Field(None, ge=0, le=80, description="Null for salaried / unknown")
    monthly_income: float | None = Field(None, gt=0, description="Null if not documented")
    bureau_score: int | None = Field(None, ge=300, le=900, description="Null = new to credit")
    active_loans_count: int = Field(ge=0, le=50)
    existing_monthly_obligations: float = Field(ge=0)
    previous_defaults_count: int = Field(ge=0, le=50)
    previous_delinquency_count: int = Field(ge=0, le=200)
    vehicle_category: VehicleCategory
    vehicle_value: float = Field(gt=0)
    vehicle_age: int = Field(ge=0, le=40, description="0 for a new vehicle")
    principal_amount: float = Field(gt=0, description="Loan amount applied for")
    tenure_months: int = Field(ge=6, le=120)
    interest_rate_pct: float = Field(ge=0, le=60, description="Quoted annual reducing-balance rate; used for EMI")

    @model_validator(mode="after")
    def loan_not_above_vehicle_value(self):
        if self.principal_amount > self.vehicle_value:
            raise ValueError("principal_amount cannot exceed vehicle_value")
        return self


class ReasonItem(ApiModel):
    feature: str
    label: str
    display_value: str
    effect_log_odds: float


class CreditPrediction(ApiModel):
    application_ref: str | None
    probability_of_default: float
    risk_band: Literal["low", "medium", "high"]
    suggested_next_step: str
    increases_risk: list[ReasonItem]
    reduces_risk: list[ReasonItem]
    reference_probability: float
    explanation_note: str
    derived_features: dict[str, float | None]
    warnings: list[str]
    thresholds: dict[str, float]
    scoring_model: ModelRef
    decision_support_only: str


class CreditBatchRequest(RequestModel):
    applications: list[CreditApplication] = Field(min_length=1)


class CreditBatchResponse(ApiModel):
    count: int
    band_counts: dict[str, int]
    results: list[CreditPrediction]