"""Configuration settings for the DrillPulse Computer Vision & AI Worker."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class WorkerSettings(BaseSettings):
    """Typed environment variables for Celery CV worker and LLM prescriber."""

    database_url: str = (
        "postgresql+psycopg2://drillpulse:drillpulse_local_pwd@db:5432/drillpulse"
    )
    redis_url: str = "redis://redis:6379/0"
    celery_broker_url: str = "redis://redis:6379/0"
    celery_result_backend: str = "redis://redis:6379/1"

    cv_sample_fps: int = 5
    cv_frame_width: int = 1920
    cv_frame_height: int = 1080
    cv_gap_threshold_meters: float = 5.0
    cv_desync_threshold_meters: float = 1.5
    cv_realignment_benchmark_sec: float = 3.5
    cv_min_aligned_defenders: int = 8
    yolo_model_name: str = "yolo11n.pt"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_worker_settings() -> WorkerSettings:
    """Return cached WorkerSettings singleton."""
    return WorkerSettings()
