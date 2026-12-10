"""FastAPI application entrypoint with automatic PostgreSQL initialization and CORS."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import init_db
from app.routers import export_project, health, matches

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("drillpulse.api")
settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize PostgreSQL tables and default club seed on API boot."""
    logger.info("Starting %s v%s...", settings.app_name, settings.app_version)
    init_db()
    yield
    logger.info("Shutting down %s.", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    description=(
        "API B2B d'analyse tactique rugby par Computer Vision (5 FPS) "
        "et prescription automatique de 3 ateliers d'entraînement."
    ),
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(matches.router)
app.include_router(export_project.router)


@app.get("/", tags=["root"])
def root() -> dict[str, str]:
    """Root API banner with documentation pointers."""
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/health",
        "matches": "/api/matches",
    }
