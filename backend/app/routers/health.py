"""Health check endpoint verifying FastAPI, PostgreSQL 16, and Redis 7 connectivity."""

from __future__ import annotations

from datetime import datetime, timezone

import redis
from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])
settings = get_settings()


@router.get("/health", response_model=HealthResponse)
def health_check(response: Response, db: Session = Depends(get_db)) -> HealthResponse:
    """Return real-time connectivity status for API, PostgreSQL, and Redis."""
    db_status = "connected"
    redis_status = "connected"

    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        db_status = f"error: {exc.__class__.__name__}"

    try:
        r_client = redis.from_url(settings.redis_url, socket_connect_timeout=2)
        if not r_client.ping():
            redis_status = "unreachable"
    except Exception as exc:
        redis_status = f"error: {exc.__class__.__name__}"

    overall_ok = db_status == "connected" and redis_status == "connected"
    if not overall_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if overall_ok else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        database=db_status,
        redis=redis_status,
        timestamp=datetime.now(timezone.utc),
    )
