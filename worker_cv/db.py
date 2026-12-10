"""PostgreSQL persistence layer for the Celery Computer Vision worker."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker

from config import get_worker_settings
from shared.constants import MatchStatus
from shared.contracts import DiagnosticMetricsPayload, TrainingPrescriptionPayload

try:
    from orm_models import Match, TacticalDiagnostic, TrainingDrill
except ImportError:  # Fallback when running from repo root on host CLI
    from backend.app.models import Match, TacticalDiagnostic, TrainingDrill  # type: ignore[no-redef]

logger = logging.getLogger("drillpulse.worker.db")
settings = get_worker_settings()

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)
WorkerSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def update_match_progress(
    match_id: str,
    *,
    status: MatchStatus,
    progress_pct: int,
    stage: str,
    error_message: str | None = None,
    resolved_title: str | None = None,
) -> tuple[str, str]:
    """Update match processing progress in PostgreSQL and return (title, opponent)."""
    match_uuid = uuid.UUID(match_id)
    with WorkerSessionLocal() as db:
        match = db.get(Match, match_uuid)
        if match is None:
            raise ValueError(f"Match {match_id} not found in PostgreSQL")
        match.status = status.value
        match.progress_pct = max(0, min(100, progress_pct))
        match.current_stage = stage
        match.error_message = error_message
        if resolved_title and match.title.startswith("Analyse Match"):
            match.title = resolved_title[:220]
        match.updated_at = datetime.now(timezone.utc)
        title = match.title
        opponent = match.opponent
        db.commit()
        return title, opponent


def persist_match_results(
    match_id: str,
    diagnostic_payload: DiagnosticMetricsPayload,
    prescription_payload: TrainingPrescriptionPayload,
) -> None:
    """Atomically store TacticalDiagnostic and the 3 prescribed TrainingDrills in PostgreSQL."""
    match_uuid = uuid.UUID(match_id)
    with WorkerSessionLocal() as db:
        match = db.get(Match, match_uuid)
        if match is None:
            raise ValueError(f"Match {match_id} not found in PostgreSQL")

        # Clean up any prior diagnostic/drills if re-analyzing
        db.execute(delete(TrainingDrill).where(TrainingDrill.match_id == match_uuid))
        db.execute(delete(TacticalDiagnostic).where(TacticalDiagnostic.match_id == match_uuid))
        db.flush()

        d_line = diagnostic_payload.metrics.defensive_line
        realign = diagnostic_payload.metrics.realignment_speed

        diagnostic_row = TacticalDiagnostic(
            match_id=match_uuid,
            effective_play_duration_sec=diagnostic_payload.effective_play_duration_sec,
            sampled_frames_count=diagnostic_payload.sampled_frames_count,
            avg_spacing_meters=d_line.avg_spacing_meters,
            max_gap_meters=d_line.max_gap_meters,
            critical_gaps_count=d_line.critical_gaps_count,
            desync_rushes_count=d_line.desync_rushes_count,
            line_integrity_score=d_line.line_integrity_score,
            avg_realignment_sec=realign.avg_realignment_sec,
            target_benchmark_sec=realign.target_benchmark_sec,
            tactical_summary=prescription_payload.tactical_summary,
            priority_focus=prescription_payload.priority_focus,
            prescription_source=prescription_payload.prescription_source,
            metrics_json=diagnostic_payload.model_dump(mode="json"),
        )
        db.add(diagnostic_row)
        db.flush()

        for drill in prescription_payload.prescribed_drills:
            drill_row = TrainingDrill(
                match_id=match_uuid,
                diagnostic_id=diagnostic_row.id,
                priority_order=drill.priority_order,
                category=drill.category,
                title=drill.title,
                duration_min=drill.duration_min,
                intensity=drill.intensity,
                players_involved=drill.players_involved,
                equipment=drill.equipment,
                objective=drill.objective,
                target_metric_reference=drill.target_metric_reference,
                setup=drill.setup,
                instructions=drill.instructions,
                key_coaching_points=drill.key_coaching_points,
                success_criteria=drill.success_criteria,
            )
            db.add(drill_row)

        match.status = MatchStatus.COMPLETED.value
        match.progress_pct = 100
        match.current_stage = "Diagnostic tactique & 3 fiches ateliers générés"
        match.error_message = None
        match.updated_at = datetime.now(timezone.utc)

        db.commit()
        logger.info(
            "Persisted TacticalDiagnostic (%s) + %d TrainingDrills for match %s",
            diagnostic_row.id,
            len(prescription_payload.prescribed_drills),
            match_id,
        )
