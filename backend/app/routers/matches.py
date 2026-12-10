"""REST endpoints for Clubs, Match creation (with Celery dispatch), and Tactical Reports."""

from __future__ import annotations

import random
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.celery_client import dispatch_match_analysis
from app.database import ensure_default_club, get_db
from app.models import Club, Match, TacticalDiagnostic, utc_now
from app.schemas import (
    ClubCreate,
    ClubRead,
    MatchCreate,
    MatchDetailRead,
    MatchKPIPreview,
    MatchListItemRead,
    TacticalDiagnosticRead,
    TrainingDrillRead,
)
from shared.constants import MatchStatus

router = APIRouter(prefix="/api", tags=["matches"])

DEMO_PRESETS: list[dict[str, str]] = [
    {
        "title": "J14 — RC Valbonne vs US Seynoise (Caméra Veo 180°)",
        "opponent": "US Seynoise Rugby",
        "competition": "Fédérale 2 — Poule 4",
        "video_url": "https://app.veo.co/matches/demo-j14-valbonne-seyne-1080p.mp4",
    },
    {
        "title": "J15 — RC Valbonne vs Stade Niçois Espoirs (Caméra Veo 180°)",
        "opponent": "Stade Niçois Espoirs",
        "competition": "Fédérale 2 — Poule 4",
        "video_url": "https://app.veo.co/matches/demo-j15-valbonne-nice-1080p.mp4",
    },
    {
        "title": "J16 — RC Valbonne vs AS Monaco Rugby (Caméra Veo 180°)",
        "opponent": "AS Monaco Rugby",
        "competition": "Fédérale 2 — Poule 4",
        "video_url": "https://app.veo.co/matches/demo-j16-valbonne-monaco-1080p.mp4",
    },
]


def _serialize_match_list_item(match: Match) -> MatchListItemRead:
    """Convert SQLAlchemy Match entity into MatchListItemRead."""
    kpis: MatchKPIPreview | None = None
    if match.diagnostic is not None:
        kpis = MatchKPIPreview(
            avg_spacing_meters=match.diagnostic.avg_spacing_meters,
            critical_gaps_count=match.diagnostic.critical_gaps_count,
            desync_rushes_count=match.diagnostic.desync_rushes_count,
            avg_realignment_sec=match.diagnostic.avg_realignment_sec,
            line_integrity_score=match.diagnostic.line_integrity_score,
            drills_count=len(match.drills),
        )

    return MatchListItemRead(
        id=match.id,
        club_id=match.club_id,
        club_name=match.club.name if match.club else "RC Valbonne Rugby",
        club_division=match.club.division if match.club else "Fédérale 2",
        title=match.title,
        opponent=match.opponent,
        competition=match.competition,
        match_date=match.match_date,
        video_url=match.video_url,
        is_demo=match.is_demo,
        status=match.status,
        progress_pct=match.progress_pct,
        current_stage=match.current_stage,
        celery_task_id=match.celery_task_id,
        error_message=match.error_message,
        created_at=match.created_at,
        updated_at=match.updated_at,
        kpis=kpis,
    )


def _serialize_match_detail(match: Match) -> MatchDetailRead:
    """Convert SQLAlchemy Match entity with Diagnostic & 3 Drills into MatchDetailRead."""
    diag_read = (
        TacticalDiagnosticRead.model_validate(match.diagnostic)
        if match.diagnostic is not None
        else None
    )
    drills_sorted = sorted(match.drills, key=lambda d: d.priority_order)
    drills_read = [TrainingDrillRead.model_validate(d) for d in drills_sorted]

    return MatchDetailRead(
        id=match.id,
        club_id=match.club_id,
        club_name=match.club.name if match.club else "RC Valbonne Rugby",
        club_division=match.club.division if match.club else "Fédérale 2",
        title=match.title,
        opponent=match.opponent,
        competition=match.competition,
        match_date=match.match_date,
        video_url=match.video_url,
        is_demo=match.is_demo,
        status=match.status,
        progress_pct=match.progress_pct,
        current_stage=match.current_stage,
        celery_task_id=match.celery_task_id,
        error_message=match.error_message,
        created_at=match.created_at,
        updated_at=match.updated_at,
        diagnostic=diag_read,
        drills=drills_read,
    )


def _resolve_club(db: Session, club_id: uuid.UUID | None, club_name: str | None) -> Club:
    """Find requested club by ID or name, falling back to seeded default club."""
    if club_id is not None:
        club = db.get(Club, club_id)
        if club is not None:
            return club

    if club_name and club_name.strip():
        clean_name = club_name.strip()
        existing = db.scalars(select(Club).where(Club.name == clean_name)).first()
        if existing is not None:
            return existing
        created = Club(name=clean_name, division="Fédérale 2", primary_color="#22c55e")
        db.add(created)
        db.commit()
        db.refresh(created)
        return created

    return ensure_default_club(db)


def _create_and_enqueue_match(db: Session, payload: MatchCreate) -> MatchDetailRead:
    """Persist Match row in Postgres and dispatch Celery analysis job."""
    club = _resolve_club(db, payload.club_id, payload.club_name)
    match = Match(
        club_id=club.id,
        title=payload.title or f"Analyse Match — vs {payload.opponent}",
        opponent=payload.opponent,
        competition=payload.competition,
        match_date=payload.match_date or datetime.now(timezone.utc),
        video_url=payload.video_url,
        is_demo=payload.is_demo,
        status=MatchStatus.PENDING.value,
        progress_pct=5,
        current_stage="Match enregistré • Envoi au worker Computer Vision (5 FPS)...",
    )
    db.add(match)
    db.commit()
    db.refresh(match)

    try:
        task_id = dispatch_match_analysis(
            match_id=str(match.id),
            video_url=match.video_url,
            is_demo=match.is_demo,
            clip_duration_sec=payload.clip_duration_sec,
            defense_side=payload.defense_side,
        )
        match.celery_task_id = task_id
        match.updated_at = utc_now()
        db.commit()
        db.refresh(match)
    except Exception as exc:
        match.status = MatchStatus.FAILED.value
        match.error_message = f"Erreur d'envoi Celery/Redis: {exc}"
        match.current_stage = "Échec de mise en file d'attente"
        db.commit()
        db.refresh(match)

    # Reload relationships cleanly
    hydrated = db.scalars(
        select(Match)
        .options(
            joinedload(Match.club),
            joinedload(Match.diagnostic),
            joinedload(Match.drills),
        )
        .where(Match.id == match.id)
    ).unique().one()
    return _serialize_match_detail(hydrated)


@router.get("/clubs", response_model=list[ClubRead])
def list_clubs(db: Session = Depends(get_db)) -> list[ClubRead]:
    """Return all registered rugby clubs (ensuring default club exists)."""
    ensure_default_club(db)
    clubs = db.scalars(select(Club).order_by(Club.created_at.asc())).all()
    return [ClubRead.model_validate(c) for c in clubs]


@router.post("/clubs", response_model=ClubRead, status_code=status.HTTP_201_CREATED)
def create_club(payload: ClubCreate, db: Session = Depends(get_db)) -> ClubRead:
    """Register a new rugby club."""
    existing = db.scalars(select(Club).where(Club.name == payload.name.strip())).first()
    if existing is not None:
        return ClubRead.model_validate(existing)

    club = Club(
        name=payload.name.strip(),
        division=payload.division.strip(),
        primary_color=payload.primary_color.strip(),
    )
    db.add(club)
    db.commit()
    db.refresh(club)
    return ClubRead.model_validate(club)


@router.post(
    "/matches",
    response_model=MatchDetailRead,
    status_code=status.HTTP_201_CREATED,
)
def create_match(payload: MatchCreate, db: Session = Depends(get_db)) -> MatchDetailRead:
    """Create a match analysis job and enqueue the Celery Computer Vision pipeline."""
    return _create_and_enqueue_match(db, payload)


@router.post(
    "/matches/demo",
    response_model=MatchDetailRead,
    status_code=status.HTTP_201_CREATED,
)
def create_demo_match(db: Session = Depends(get_db)) -> MatchDetailRead:
    """One-click demo match launcher using a realistic panoramic Veo Fédérale preset."""
    existing_count = len(db.scalars(select(Match.id)).all())
    preset = DEMO_PRESETS[existing_count % len(DEMO_PRESETS)]
    payload = MatchCreate(
        title=preset["title"],
        opponent=preset["opponent"],
        competition=preset["competition"],
        video_url=preset["video_url"],
        is_demo=True,
    )
    return _create_and_enqueue_match(db, payload)


@router.get("/matches", response_model=list[MatchListItemRead])
def list_matches(db: Session = Depends(get_db)) -> list[MatchListItemRead]:
    """List all matches with real-time CV status and tactical KPI preview."""
    stmt = (
        select(Match)
        .options(
            joinedload(Match.club),
            joinedload(Match.diagnostic),
            joinedload(Match.drills),
        )
        .order_by(Match.created_at.desc())
    )
    matches = db.scalars(stmt).unique().all()
    return [_serialize_match_list_item(m) for m in matches]


@router.get("/matches/{match_id}", response_model=MatchDetailRead)
def get_match_detail(match_id: uuid.UUID, db: Session = Depends(get_db)) -> MatchDetailRead:
    """Retrieve complete match status, geometric diagnostic JSON, and 3 prescribed drills."""
    stmt = (
        select(Match)
        .options(
            joinedload(Match.club),
            joinedload(Match.diagnostic),
            joinedload(Match.drills),
        )
        .where(Match.id == match_id)
    )
    match = db.scalars(stmt).unique().first()
    if match is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Match introuvable: {match_id}",
        )
    return _serialize_match_detail(match)


@router.post("/matches/{match_id}/reanalyze", response_model=MatchDetailRead)
def reanalyze_match(match_id: uuid.UUID, db: Session = Depends(get_db)) -> MatchDetailRead:
    """Reset match diagnostic and re-trigger asynchronous Celery analysis."""
    stmt = (
        select(Match)
        .options(
            joinedload(Match.club),
            joinedload(Match.diagnostic),
            joinedload(Match.drills),
        )
        .where(Match.id == match_id)
    )
    match = db.scalars(stmt).unique().first()
    if match is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Match introuvable: {match_id}",
        )

    if match.diagnostic is not None:
        db.delete(match.diagnostic)
        db.flush()

    match.status = MatchStatus.PENDING.value
    match.progress_pct = 5
    match.error_message = None
    match.current_stage = "Relance de l'analyse Computer Vision..."
    task_id = dispatch_match_analysis(
        match_id=str(match.id),
        video_url=match.video_url,
        is_demo=match.is_demo,
    )
    match.celery_task_id = task_id
    match.updated_at = utc_now()
    db.commit()

    refreshed = db.scalars(stmt).unique().one()
    return _serialize_match_detail(refreshed)
