from fastapi import APIRouter, HTTPException, Request

router = APIRouter(tags=["service"])


@router.get("/health")
def health() -> dict:
    """Process is up (does not check models)."""
    return {"status": "ok"}


@router.get("/ready")
def ready(request: Request) -> dict:
    """Models, calibrators, thresholds and policies loaded."""
    reg = getattr(request.app.state, "registry", None)
    if reg is None:
        raise HTTPException(status_code=503, detail="models not loaded")
    return {"status": "ready", "credit_model": reg.credit.version, "early_warning_model": reg.early_warning.version}