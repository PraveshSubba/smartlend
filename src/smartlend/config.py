"""Central settings loaded from environment variables (.env in development)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class DbSettings:
    user: str
    password: str
    host: str
    port: int
    name: str


def _require(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {key}")
    return value


def get_db_settings() -> DbSettings:
    return DbSettings(
        user=_require("POSTGRES_USER"),
        password=_require("POSTGRES_PASSWORD"),
        host=_require("POSTGRES_HOST"),
        port=int(_require("POSTGRES_PORT")),
        name=_require("POSTGRES_DB"),
    )