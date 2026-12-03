from fastapi import HTTPException, Request

from smartlend.serving.registry import Registry


def get_registry(request: Request) -> Registry:
    reg = getattr(request.app.state, "registry", None)
    if reg is None:
        raise HTTPException(status_code=503, detail="Models are not loaded; check /ready and the server log.")
    return reg


def enforce_batch_limit(n: int, cfg: dict) -> None:
    limit = int(cfg["max_batch_size"])
    if n > limit:
        raise HTTPException(status_code=422, detail=f"Batch of {n} exceeds the limit of {limit}.")