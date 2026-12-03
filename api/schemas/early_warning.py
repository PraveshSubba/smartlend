from datetime import date
from typing import Literal

from pydantic import Field, model_validator

from api.schemas.common import ApiModel, ModelRef, RequestModel
from api.schemas.credit import VehicleCategory


class EwSnapshot(RequestModel):
    """Snapshot features as produced by the snapshot pipeline (all as of the snapshot date)."""
    loan_ref: str | None = Field(None, max_length=64)
    disbursement_date: date
    dpd: int = Field(ge=0, le=29, description="Current days past due. Accounts at 30+ are outside this model.")
    dpd_lag1: int | None = Field(None, ge=0, description="DPD at the previous month-end; null for a new loan")
    dpd_lag2: int | None = Field(None, ge=0)
    dpd_lag3: int | None = Field(None, ge=0)
    max_dpd_3m: int = Field(ge=0)
    max_dpd_6m: int = Field(ge=0)
    months_in_arrears_6m: int = Field(ge=0, le=6)
    months_30plus_to_date: int = Field(ge=0)
    n_recent: int = Field(ge=0, le=6, description="Instalments due in the last-6 window")
    late_6: int = Field(ge=0, le=6, description="Of those, how many were paid late or are unpaid")
    avg_days_late_6: float | None = Field(None, ge=0)
    max_days_late_6: float | None = Field(None, ge=0)
    n_due_all: int = Field(ge=0, description="Instalments due so far")
    n_unpaid_overdue: int = Field(ge=0)
    n_ontime_all: int = Field(ge=0)
    loan_age_months: int = Field(ge=0)
    tenure_months: int = Field(ge=6, le=120)
    outstanding_principal: float = Field(ge=0)
    principal_amount: float = Field(gt=0)
    bureau_score: int | None = Field(None, ge=300, le=900)
    previous_delinquency_count: int = Field(ge=0)
    emi_to_income: float | None = Field(None, ge=0)
    vehicle_category: VehicleCategory

    @model_validator(mode="after")
    def consistency(self):
        if self.max_dpd_3m < self.dpd:
            raise ValueError("max_dpd_3m cannot be below the current dpd")
        if self.max_dpd_6m < self.max_dpd_3m:
            raise ValueError("max_dpd_6m cannot be below max_dpd_3m")
        if self.late_6 > self.n_recent:
            raise ValueError("late_6 cannot exceed n_recent")
        if self.n_ontime_all > self.n_due_all:
            raise ValueError("n_ontime_all cannot exceed n_due_all")
        if self.outstanding_principal > self.principal_amount * 1.0001:
            raise ValueError("outstanding_principal cannot exceed principal_amount")
        return self


Tier = Literal["tier_1", "tier_2", "tier_3", "none"]
TierMethod = Literal["reference_cutoffs", "rank_in_batch"]


class EwPrediction(ApiModel):
    loan_ref: str | None
    delinquency_probability: float
    tier: Tier
    tier_method: TierMethod
    recommended_action: str
    human_review_field_visit: bool
    early_warning_indicators: list[str]
    indicators_note: str
    warnings: list[str]
    scoring_model: ModelRef
    decision_support_only: str


class EwBatchRequest(RequestModel):
    accounts: list[EwSnapshot] = Field(min_length=1)
    tier_method: TierMethod = Field("reference_cutoffs",
                                    description="rank_in_batch matches the evaluated policy only when the batch "
                                                "is the whole monthly eligible portfolio")


class EwBatchResponse(ApiModel):
    count: int
    tier_counts: dict[str, int]
    results: list[EwPrediction]