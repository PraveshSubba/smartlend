from typing import Any

from fastapi import APIRouter, Depends

from api.dependencies import get_registry
from smartlend.serving.registry import Registry

router = APIRouter(tags=["service"])


@router.get("/model-info")
def model_info(reg: Registry = Depends(get_registry)) -> dict[str, Any]:
    """Versions, features, frozen thresholds, tier policy and the evaluation summaries."""
    return reg.info()