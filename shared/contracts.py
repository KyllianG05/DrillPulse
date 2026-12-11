"""Strict Pydantic v2 JSON contracts shared between Worker CV, LLM Prescriber, and FastAPI Backend."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class PlayerNode2D(BaseModel):
    """Projected 2D metric coordinates of a tracked player on the 100m x 70m pitch."""

    track_id: int
    jersey_number: int = Field(..., ge=1, le=30)
    role: str
    team: Literal["defense", "attack"]
    x: float = Field(..., ge=-10.0, le=110.0, description="Longitudinal meters (0=own try-line, 100=opp try-line)")
    y: float = Field(..., ge=0.0, le=70.0, description="Lateral meters (0=left touchline, 70=right touchline)")
    in_first_curtain: bool = True
    is_breach_edge: bool = False
    is_desync: bool = False
    line_offset_m: float = 0.0


class BreachZone2D(BaseModel):
    """Highlighted lateral breach (> 5.0m) between two adjacent first-curtain defenders."""

    left_defender_number: int
    right_defender_number: int
    x_center: float
    left_x: float | None = None
    right_x: float | None = None
    y_start: float
    y_end: float
    gap_meters: float
    zone_label: str


class PitchSnapshot2D(BaseModel):
    """Interactive 2D tactical frame snapshot rendered on the Coach SVG Rugby Pitch."""

    snapshot_id: str
    timestamp: str
    match_second: int
    event_type: Literal["critical_gap", "slow_realignment", "desync_rush"]
    headline: str
    tactical_note: str
    zone: str
    ball_x: float
    ball_y: float
    ruck_x: float
    ruck_y: float
    median_line_x: float
    severity_value: float
    severity_unit: str
    players: list[PlayerNode2D]
    breaches: list[BreachZone2D] = Field(default_factory=list)
    frame_jpeg_data_url: str | None = None
    defense_kit_hex: str | None = None
    attack_kit_hex: str | None = None
    officials_count: int = 0
    phase_type: Literal["open_play", "set_piece"] = "open_play"


class DefensiveGapEvent(BaseModel):
    """Single defensive spacing breach > 5.0 meters."""

    timestamp: str
    match_second: int = 0
    gap_meters: float
    zone: str
    defenders_involved: str = ""
    snapshot_id: str = ""


class DesyncRushEvent(BaseModel):
    """Single desynchronized shooter/pillar offset > 1.5m from defensive line median."""

    timestamp: str
    match_second: int = 0
    offset_meters: float
    direction: Literal["rush_ahead", "lag_behind"]
    defender_label: str
    zone: str
    snapshot_id: str = ""


class SlowRealignmentPhase(BaseModel):
    """Single collective defensive realignment phase exceeding benchmark after fixation."""

    timestamp: str
    match_second: int = 0
    duration_sec: float
    aligned_defenders_count: int = 8
    context: str
    zone: str = "milieu_terrain_axe"
    snapshot_id: str = ""


class DefensiveLineMetrics(BaseModel):
    """Aggregated defensive curtain geometry metrics."""

    avg_spacing_meters: float
    max_gap_meters: float
    critical_gaps_count: int
    worst_gaps: list[DefensiveGapEvent]
    desync_rushes_count: int
    desync_events: list[DesyncRushEvent] = Field(default_factory=list)
    line_integrity_score: int = Field(..., ge=0, le=100)


class RealignmentSpeedMetrics(BaseModel):
    """Aggregated collective realignment speed metrics after breakdown fixation."""

    avg_realignment_sec: float
    target_benchmark_sec: float = 3.5
    phases_measured_count: int = 0
    slow_phases_count: int = 0
    slowest_phases: list[SlowRealignmentPhase]


class MatchMetricsBundle(BaseModel):
    """Core metrics dictionary transmitted to the LLM Prescriber."""

    defensive_line: DefensiveLineMetrics
    realignment_speed: RealignmentSpeedMetrics


class DiagnosticMetricsPayload(BaseModel):
    """Complete output of the Computer Vision pipeline (diagnostic_metrics.json)."""

    match_id: str
    pipeline_mode: Literal["real_cv_yolo11", "synthetic_homography_sim"] = "synthetic_homography_sim"
    device_used: str = "cpu"
    sample_fps: int = 5
    sampled_frames_count: int
    effective_play_duration_sec: int
    dead_time_filtered_sec: int = 2660
    homography_reprojection_error_m: float = 0.18
    metrics: MatchMetricsBundle
    timeline_snapshots: list[PitchSnapshot2D] = Field(default_factory=list)


class PrescribedDrillPayload(BaseModel):
    """Structured rugby training drill card prescribed for Tuesday evening session."""

    priority_order: int = Field(..., ge=1, le=3)
    category: str
    title: str
    duration_min: int = Field(..., ge=10, le=45)
    intensity: str = "Haute"
    players_involved: str = "8 Défenseurs vs 10 Attaquants"
    equipment: list[str] = Field(default_factory=list)
    objective: str
    target_metric_reference: str
    setup: str
    instructions: str
    key_coaching_points: list[str] = Field(..., min_length=2)
    success_criteria: str


class TrainingPrescriptionPayload(BaseModel):
    """Strict structured output from LLM / Deterministic RAG prescriber."""

    tactical_summary: str
    priority_focus: str
    prescription_source: str = "deterministic_local_rag"
    prescribed_drills: list[PrescribedDrillPayload] = Field(..., min_length=3, max_length=3)
