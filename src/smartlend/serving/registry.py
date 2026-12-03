"""Loads every model, calibrator, frozen threshold and policy once at start-up."""
from __future__ import annotations

from datetime import datetime, timezone

import yaml

from smartlend.config import PROJECT_ROOT
from smartlend.serving.credit_service import CreditService
from smartlend.serving.ew_service import EwService


def load_api_config() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "configs" / "api.yaml").read_text(encoding="utf-8"))


class Registry:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_api_config()
        self.credit = CreditService(self.cfg)
        self.early_warning = EwService(self.cfg)
        self.loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def info(self) -> dict:
        return {"disclaimer": "All models are trained on SIMULATED data and are decision-support tools only.",
                "loaded_at": self.loaded_at, "credit_risk": self.credit.info(),
                "early_warning": self.early_warning.info()}