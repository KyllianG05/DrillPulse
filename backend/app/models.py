"""SQLAlchemy 2.0 ORM models: Club, Match, TacticalDiagnostic, TrainingDrill."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from shared.constants import MatchStatus


def utc_now() -> datetime:
    """Return timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for DrillPulse database tables."""


class Club(Base):
    """Rugby club owning match recordings and tactical reports."""

    __tablename__ = "clubs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False, unique=True, index=True)
    division: Mapped[str] = mapped_column(String(80), nullable=False, default="Fédérale 2")
    primary_color: Mapped[str] = mapped_column(String(20), nullable=False, default="#22c55e")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    matches: Mapped[list["Match"]] = relationship(
        "Match", back_populates="club", cascade="all, delete-orphan"
    )


class Match(Base):
    """Panoramic match video submission (Veo / MP4) and async processing lifecycle."""

    __tablename__ = "matches"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    club_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("clubs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(220), nullable=False)
    opponent: Mapped[str] = mapped_column(String(160), nullable=False, default="Adversaire")
    competition: Mapped[str] = mapped_column(
        String(120), nullable=False, default="Championnat Fédérale"
    )
    match_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    video_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=MatchStatus.PENDING.value, index=True
    )
    progress_pct: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    current_stage: Mapped[str] = mapped_column(
        String(180), nullable=False, default="En file d'attente Celery..."
    )
    celery_task_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    club: Mapped["Club"] = relationship("Club", back_populates="matches")
    diagnostic: Mapped["TacticalDiagnostic | None"] = relationship(
        "TacticalDiagnostic",
        back_populates="match",
        uselist=False,
        cascade="all, delete-orphan",
    )
    drills: Mapped[list["TrainingDrill"]] = relationship(
        "TrainingDrill",
        back_populates="match",
        order_by="TrainingDrill.priority_order",
        cascade="all, delete-orphan",
    )


class TacticalDiagnostic(Base):
    """Geometric defensive curtain & collective realignment diagnostic produced by CV + AI."""

    __tablename__ = "tactical_diagnostics"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    match_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("matches.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )

    effective_play_duration_sec: Mapped[int] = mapped_column(Integer, nullable=False)
    sampled_frames_count: Mapped[int] = mapped_column(Integer, nullable=False, default=10700)

    avg_spacing_meters: Mapped[float] = mapped_column(Float, nullable=False)
    max_gap_meters: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    critical_gaps_count: Mapped[int] = mapped_column(Integer, nullable=False)
    desync_rushes_count: Mapped[int] = mapped_column(Integer, nullable=False)
    line_integrity_score: Mapped[int] = mapped_column(Integer, nullable=False, default=72)

    avg_realignment_sec: Mapped[float] = mapped_column(Float, nullable=False)
    target_benchmark_sec: Mapped[float] = mapped_column(Float, nullable=False, default=3.5)

    tactical_summary: Mapped[str] = mapped_column(Text, nullable=False)
    priority_focus: Mapped[str] = mapped_column(Text, nullable=False)
    prescription_source: Mapped[str] = mapped_column(
        String(64), nullable=False, default="deterministic_local_rag"
    )

    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    match: Mapped["Match"] = relationship("Match", back_populates="diagnostic")
    drills: Mapped[list["TrainingDrill"]] = relationship(
        "TrainingDrill",
        back_populates="diagnostic",
        order_by="TrainingDrill.priority_order",
        cascade="all, delete-orphan",
    )


class TrainingDrill(Base):
    """Printable Tuesday training session drill prescribed from detected defensive flaws."""

    __tablename__ = "training_drills"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    match_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("matches.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    diagnostic_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tactical_diagnostics.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    priority_order: Mapped[int] = mapped_column(Integer, nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False)
    title: Mapped[str] = mapped_column(String(220), nullable=False)
    duration_min: Mapped[int] = mapped_column(Integer, nullable=False)
    intensity: Mapped[str] = mapped_column(String(48), nullable=False, default="Haute")
    players_involved: Mapped[str] = mapped_column(
        String(140), nullable=False, default="8 Défenseurs vs 10 Attaquants"
    )
    equipment: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)

    objective: Mapped[str] = mapped_column(Text, nullable=False)
    target_metric_reference: Mapped[str] = mapped_column(String(260), nullable=False, default="")
    setup: Mapped[str] = mapped_column(Text, nullable=False)
    instructions: Mapped[str] = mapped_column(Text, nullable=False)
    key_coaching_points: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    success_criteria: Mapped[str] = mapped_column(Text, nullable=False, default="")

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    match: Mapped["Match"] = relationship("Match", back_populates="drills")
    diagnostic: Mapped["TacticalDiagnostic"] = relationship(
        "TacticalDiagnostic", back_populates="drills"
    )
