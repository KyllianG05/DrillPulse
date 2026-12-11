"""Pydantic v2 request and response schemas for the DrillPulse REST API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ClubCreate(BaseModel):
    """Payload to create a new rugby club."""

    name: str = Field(..., min_length=2, max_length=160)
    division: str = Field(default="Fédérale 2", max_length=80)
    primary_color: str = Field(default="#22c55e", max_length=20)


class ClubRead(BaseModel):
    """Serialized rugby club representation."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    division: str
    primary_color: str
    created_at: datetime


class MatchCreate(BaseModel):
    """Payload to submit a match video (Veo URL, local MP4 path, or 1-click demo)."""

    title: str | None = Field(default=None, max_length=220)
    opponent: str = Field(default="US Seynoise Rugby", max_length=160)
    competition: str = Field(default="Fédérale 2 — Poule 4", max_length=120)
    video_url: str = Field(
        default="https://app.veo.co/matches/demo-federale-panoramic-1080p.mp4",
        max_length=1024,
    )
    is_demo: bool = Field(default=False)
    club_id: uuid.UUID | None = Field(default=None)
    club_name: str | None = Field(default=None, max_length=160)
    match_date: datetime | None = Field(default=None)
    clip_duration_sec: int = Field(default=30, ge=15, le=600)
    defense_side: str = Field(default="auto", pattern="^(auto|left|right|dark_kit|vivid_kit)$")

    @model_validator(mode="after")
    def normalize_demo_and_title(self) -> "MatchCreate":
        url_lower = (self.video_url or "").strip().lower()
        if not url_lower:
            self.video_url = "https://app.veo.co/matches/demo-federale-panoramic-1080p.mp4"
            self.is_demo = True
        elif "mock" in url_lower or "demo" in url_lower:
            self.is_demo = True

        if not self.title or not self.title.strip():
            prefix = "Match Démo Veo" if self.is_demo else "Analyse Match"
            self.title = f"{prefix} — vs {self.opponent.strip() or 'Adversaire'}"
        else:
            self.title = self.title.strip()
        return self


class TrainingDrillRead(BaseModel):
    """Serialized printable rugby training drill card."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    match_id: uuid.UUID
    diagnostic_id: uuid.UUID
    priority_order: int
    category: str
    title: str
    duration_min: int
    intensity: str
    players_involved: str
    equipment: list[str]
    objective: str
    target_metric_reference: str
    setup: str
    instructions: str
    key_coaching_points: list[str]
    success_criteria: str
    created_at: datetime


class TacticalDiagnosticRead(BaseModel):
    """Serialized geometric defensive diagnostic and 2D pitch telemetry."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    match_id: uuid.UUID
    effective_play_duration_sec: int
    sampled_frames_count: int
    avg_spacing_meters: float
    max_gap_meters: float
    critical_gaps_count: int
    desync_rushes_count: int
    line_integrity_score: int
    avg_realignment_sec: float
    target_benchmark_sec: float
    tactical_summary: str
    priority_focus: str
    prescription_source: str
    metrics_json: dict[str, Any]
    created_at: datetime


class MatchKPIPreview(BaseModel):
    """Compact tactical KPIs embedded in dashboard match list rows."""

    avg_spacing_meters: float
    critical_gaps_count: int
    desync_rushes_count: int
    avg_realignment_sec: float
    line_integrity_score: int
    drills_count: int


class MatchListItemRead(BaseModel):
    """Dashboard summary card representation for GET /api/matches."""

    id: uuid.UUID
    club_id: uuid.UUID
    club_name: str
    club_division: str
    title: str
    opponent: str
    competition: str
    match_date: datetime
    video_url: str
    is_demo: bool
    status: str
    progress_pct: int
    current_stage: str
    celery_task_id: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    kpis: MatchKPIPreview | None = None


class MatchDetailRead(BaseModel):
    """Full match detail response for GET /api/matches/{id} including diagnostic & 3 drills."""

    id: uuid.UUID
    club_id: uuid.UUID
    club_name: str
    club_division: str
    title: str
    opponent: str
    competition: str
    match_date: datetime
    video_url: str
    is_demo: bool
    status: str
    progress_pct: int
    current_stage: str
    celery_task_id: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    diagnostic: TacticalDiagnosticRead | None = None
    drills: list[TrainingDrillRead] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service health response for GET /api/health."""

    status: str
    service: str
    version: str
    database: str
    redis: str
    timestamp: datetime
