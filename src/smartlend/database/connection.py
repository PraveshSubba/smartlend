"""SQLAlchemy engine factory."""
from __future__ import annotations

from sqlalchemy import URL, Engine, create_engine

from smartlend.config import get_db_settings


def get_engine() -> Engine:
    s = get_db_settings()
    url = URL.create(
        "postgresql+psycopg",
        username=s.user,
        password=s.password,
        host=s.host,
        port=s.port,
        database=s.name,
    )
    return create_engine(url, pool_pre_ping=True)