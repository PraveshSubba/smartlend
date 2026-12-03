"""SmartLend API. Run from the project root:  uvicorn api.main:app --reload   (docs at /docs)."""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.routes import credit, early_warning, health, model_info
from smartlend.serving.registry import Registry, load_api_config

log = logging.getLogger("smartlend.api")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"), "level": record.levelname,
                   "logger": record.name, "msg": record.getMessage()}
        payload.update(getattr(record, "ctx", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_api_config()
    configure_logging(cfg.get("log_level", "INFO"))
    try:
        app.state.registry = Registry(cfg)
        log.info("models loaded", extra={"ctx": {"credit": app.state.registry.credit.version,
                                                  "early_warning": app.state.registry.early_warning.version}})
    except Exception:
        app.state.registry = None
        log.exception("failed to load models; /ready will return 503")
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="SmartLend API (simulated data)", version="1.0.0", lifespan=lifespan,
        description=("Credit-risk and early-warning decision support for vehicle loans. All models are trained "
                     "on SIMULATED data. Outputs support human decisions and never approve, reject or escalate."))

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)          # request bodies are never logged (personal financial data)
        response.headers["X-Request-ID"] = rid
        log.info("request", extra={"ctx": {"request_id": rid, "method": request.method, "path": request.url.path,
                                           "status": response.status_code,
                                           "ms": round(1000 * (time.perf_counter() - t0), 1)}})
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error", extra={"ctx": {"path": request.url.path}})
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    for r in (health.router, model_info.router, credit.router, early_warning.router):
        app.include_router(r)
    return app


app = create_app()