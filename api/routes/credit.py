from collections import Counter

from fastapi import APIRouter, Depends

from api.dependencies import enforce_batch_limit, get_registry
from api.schemas.credit import CreditApplication, CreditBatchRequest, CreditBatchResponse, CreditPrediction
from smartlend.serving.registry import Registry

router = APIRouter(prefix="/credit-risk", tags=["credit risk"])


@router.post("/predict", response_model=CreditPrediction)
def predict(application: CreditApplication, reg: Registry = Depends(get_registry)):
    """Probability of default (90+ DPD within 12 months), risk band, reasons and suggested next step."""
    return reg.credit.score_many([application.model_dump()])[0]


@router.post("/batch", response_model=CreditBatchResponse)
def batch(req: CreditBatchRequest, reg: Registry = Depends(get_registry)):
    enforce_batch_limit(len(req.applications), reg.cfg)
    results = reg.credit.score_many([a.model_dump() for a in req.applications])
    return {"count": len(results), "band_counts": dict(Counter(r["risk_band"] for r in results)),
            "results": results}