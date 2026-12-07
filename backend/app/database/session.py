"""SQLAlchemy engine & session management supporting PostgreSQL (primary) and test DB URLs."""
from __future__ import annotations

import logging
from typing import Any, Dict, Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from ..core.config import REPO_ROOT, settings
from .models import Base

log = logging.getLogger("weathermind.database")


def _make_engine(url: str):
    kwargs: Dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


engine = _make_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

_db_state: Dict[str, Any] = {
    "configured_dialect": settings.database_url.split(":")[0].split("+")[0],
    "active_dialect": settings.database_url.split(":")[0].split("+")[0],
    "connected": False,
    "error": None,
}


def init_db(allow_sqlite_dev_fallback: bool = True) -> None:
    """Create normalized schema tables. Reports PostgreSQL connection status honestly."""
    global engine, SessionLocal
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        Base.metadata.create_all(bind=engine)
        _db_state.update(
            active_dialect=engine.dialect.name,
            connected=True,
            error=None,
        )
        log.info("Database initialized (%s)", engine.dialect.name)
    except Exception as exc:
        log.warning("Primary database connection failed (%s): %s", _db_state["configured_dialect"], exc)
        _db_state.update(connected=False, error=str(exc))
        if allow_sqlite_dev_fallback and not settings.database_url.startswith("sqlite"):
            fallback_url = f"sqlite:///{(REPO_ROOT / 'weathermind_dev.db').as_posix()}"
            engine = _make_engine(fallback_url)
            SessionLocal.configure(bind=engine)
            Base.metadata.create_all(bind=engine)
            _db_state.update(
                active_dialect="sqlite_fallback",
                connected=True,
                error=f"PostgreSQL unreachable ({exc}); using temporary local SQLite dev store until DATABASE_URL is configured.",
            )


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def db_diagnostics() -> Dict[str, Any]:
    return dict(_db_state)
