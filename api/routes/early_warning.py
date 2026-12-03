from collections import Counter

from fastapi import APIRouter, Depends

from api.dependencies import enforce_batch_limit, get_registry
from api.schemas.early_warning import EwBatchRequest, EwBatchResponse, EwPrediction, EwSnapshot
from smartlend.serving.registry import Registry

router = APIRouter(prefix="/early-warning", tags=["early warning"])


@router.post("/predict", response_model=EwPrediction)
def predict(snapshot: EwSnapshot, reg: Registry = Depends(get_registry)):
    """Probability of reaching 30+ DPD within 60 days, collections tier (from reference cutoffs), action."""
    return reg.early_warning.score_many([snapshot.model_dump()], "reference_cutoffs")[0]


@router.post("/batch", response_model=EwBatchResponse)
def batch(req: EwBatchRequest, reg: Registry = Depends(get_registry)):
    enforce_batch_limit(len(req.accounts), reg.cfg)
    results = reg.early_warning.score_many([a.model_dump() for a in req.accounts], req.tier_method)
    return {"count": len(results), "tier_counts": dict(Counter(r["tier"] for r in results)), "results": results}