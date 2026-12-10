"""Application configuration powered by Pydantic Settings."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment configuration for DrillPulse FastAPI backend."""

    app_name: str = "DrillPulse Tactical API"
    app_version: str = "1.0.0"

    database_url: str = (
        "postgresql+psycopg2://drillpulse:drillpulse_local_pwd@db:5432/drillpulse"
    )
    redis_url: str = "redis://redis:6379/0"
    celery_broker_url: str = "redis://redis:6379/0"
    celery_result_backend: str = "redis://redis:6379/1"

    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000,http://frontend:3000"

    default_club_name: str = "RC Valbonne Rugby"
    default_club_division: str = "Fédérale 2"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["*"]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()
