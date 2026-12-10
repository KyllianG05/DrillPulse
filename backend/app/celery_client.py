"""Celery producer client used by FastAPI to enqueue CV analysis tasks."""

from __future__ import annotations

import logging
from celery import Celery

from app.config import get_settings
from shared.constants import CELERY_ANALYZE_MATCH_TASK

logger = logging.getLogger("drillpulse.celery_client")
settings = get_settings()

celery_client = Celery(
    "drillpulse_producer",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_client.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)


def dispatch_match_analysis(
    match_id: str,
    video_url: str,
    is_demo: bool,
    clip_duration_sec: int = 30,
    defense_side: str = "auto",
) -> str:
    """Send asynchronous match CV + prescription task to the Redis Celery queue."""
    async_result = celery_client.send_task(
        CELERY_ANALYZE_MATCH_TASK,
        kwargs={
            "match_id": match_id,
            "video_url": video_url,
            "is_demo": is_demo,
            "clip_duration_sec": clip_duration_sec,
            "defense_side": defense_side,
        },
    )
    logger.info(
        "Dispatched Celery task %s for match_id=%s (is_demo=%s, clip=%ds, side=%s)",
        async_result.id,
        match_id,
        is_demo,
        clip_duration_sec,
        defense_side,
    )
    return str(async_result.id)
