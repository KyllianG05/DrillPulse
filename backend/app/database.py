"""Database engine, session management, and startup initialization/seeding."""

from __future__ import annotations

import logging
import time
from collections.abc import Generator

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.models import Base, Club

logger = logging.getLogger("drillpulse.db")
settings = get_settings()

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def ensure_default_club(db: Session) -> Club:
    """Fetch existing default club or create it on first boot."""
    club = db.scalars(select(Club).order_by(Club.created_at.asc())).first()
    if club is not None:
        return club

    club = Club(
        name=settings.default_club_name,
        division=settings.default_club_division,
        primary_color="#22c55e",
    )
    db.add(club)
    db.commit()
    db.refresh(club)
    logger.info("Seeded default club: %s (%s)", club.name, club.id)
    return club


def init_db(max_retries: int = 15, retry_delay_sec: float = 1.5) -> None:
    """Create all PostgreSQL tables automatically on startup and seed default Club."""
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            Base.metadata.create_all(bind=engine)
            with SessionLocal() as db:
                ensure_default_club(db)
            logger.info("PostgreSQL schema initialized successfully (attempt %d).", attempt)
            return
        except Exception as exc:  # pragma: no cover - startup resilience
            last_error = exc
            logger.warning(
                "Database not ready yet (attempt %d/%d): %s",
                attempt,
                max_retries,
                exc,
            )
            time.sleep(retry_delay_sec)

    if last_error is not None:
        raise RuntimeError(f"Could not initialize PostgreSQL database: {last_error}") from last_error
