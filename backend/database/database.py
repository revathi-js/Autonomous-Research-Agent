"""Database engine/session management (SQLAlchemy 2.x).

SQLite is used by default; set ``DATABASE_URL`` (e.g. ``postgresql+psycopg://...``)
to use PostgreSQL. Only SQLite-specific connect args are applied conditionally.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def _build_engine(url: str) -> Engine:
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
    engine = create_engine(url, **kwargs)

    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection, _record) -> None:  # pragma: no cover - trivial
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


def init_engine(url: str) -> Engine:
    """(Re)initialise the global engine and session factory."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = _build_engine(url)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        from backend.core.config import get_settings

        init_engine(get_settings().effective_database_url)
    assert _engine is not None
    return _engine


def init_db() -> None:
    """Create all tables and seed the default local user."""
    from backend.database import models  # noqa: F401  (register models)

    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    with session_scope() as db:
        if db.query(models.User).filter_by(username="local").first() is None:
            db.add(models.User(username="local", email="local@localhost"))


def _factory() -> sessionmaker[Session]:
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope for non-request code (background tasks, agents)."""
    db = _factory()()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a request-scoped session."""
    db = _factory()()
    try:
        yield db
    finally:
        db.close()
