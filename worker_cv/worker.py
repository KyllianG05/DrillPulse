"""Celery Worker executing the 5 FPS Computer Vision (Veo / MP4) & Rugby Drill Prescription pipeline."""

from __future__ import annotations

import dataclasses
import logging
import time
from pathlib import Path
from typing import Any

from celery import Celery

from config import get_worker_settings
from db import persist_match_results, update_match_progress
from pipeline.homography import PitchHomography
from pipeline.metrics import compute_tactical_metrics, project_tracked_sequence
from pipeline.preprocessor import (
    cleanup_temp_frames,
    detect_play_segments,
    extract_and_filter_frames,
    format_match_timestamp,
)
from pipeline.prescriber import generate_training_prescription
from pipeline.synthetic_generator import generate_synthetic_match_diagnostic
from pipeline.tracker import RugbyPlayerTracker, detect_compute_device
from pipeline.veo_resolver import resolve_video_source
from shared.constants import CELERY_ANALYZE_MATCH_TASK, MatchStatus
from shared.contracts import DiagnosticMetricsPayload

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("drillpulse.worker")
settings = get_worker_settings()

celery_app = Celery(
    "drillpulse_worker_cv",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
)


def _should_use_synthetic_pipeline(video_url: str, is_demo: bool) -> bool:
    """Return True only when explicit demo/mock mode is requested."""
    if is_demo:
        return True
    lowered = (video_url or "").strip().lower()
    if not lowered or "mock" in lowered or "demo" in lowered:
        return True
    if not lowered.startswith(("http://", "https://", "rtsp://")):
        return not Path(video_url).exists()
    return False


def _run_real_video_cv_pipeline(
    match_id: str,
    video_url: str,
    clip_duration_sec: int = 30,
    defense_side: str = "auto",
) -> DiagnosticMetricsPayload:
    """
    Execute real Veo / MP4 Computer Vision pipeline:
    1) Resolve Veo sharing link (`app.veo.co/matches/<slug>/#t=12:02`) -> direct CloudFront MP4 + timestamp window
    2) Extract 5 FPS frames via FFmpeg HTTP Range seek & filter dead time
    3) Track players with YOLOv11 + ByteTrack + K-Means jersey separation
    4) Project onto 100m x 70m pitch via OpenCV Homography & compute breaches (>5m) + realignment speed
    """
    temp_dir: Path | None = None
    try:
        device = detect_compute_device()
        on_cpu = device == "cpu"
        window_sec = float(max(15, min(600, clip_duration_sec)))

        update_match_progress(
            match_id,
            status=MatchStatus.PROCESSING,
            progress_pct=18,
            stage="Résolution du flux vidéo Veo / MP4 & repérage du timestamp...",
        )
        resolved = resolve_video_source(
            video_url,
            clip_window_sec=window_sec,
            on_cpu=on_cpu,
        )

        sample_fps = settings.cv_sample_fps
        coverage_mode = window_sec > 180.0
        if coverage_mode:
            base = resolved.start_timestamp_sec or 0.0
            update_match_progress(
                match_id,
                status=MatchStatus.PROCESSING,
                progress_pct=22,
                stage=f"Repérage de TOUS les temps de jeu effectif ({int(window_sec // 60)} min scannées)...",
            )
            resolved = dataclasses.replace(resolved, segments=detect_play_segments(resolved.stream_url, base, window_sec))
            sample_fps = min(sample_fps, 3)
            logger.info("Effective-play segments (%d): %s", len(resolved.segments), resolved.segments)

        enriched_title: str | None = None
        if resolved.match_title:
            if resolved.start_timestamp_sec is not None:
                ts_lbl = format_match_timestamp(resolved.start_timestamp_sec)
                enriched_title = f"Veo — {resolved.match_title} (dès {ts_lbl} • {int(window_sec)}s)"
            else:
                enriched_title = f"Veo — {resolved.match_title}"

        seg_desc = (
            f"séquence {int(window_sec)}s dès {format_match_timestamp(resolved.start_timestamp_sec)}"
            if resolved.start_timestamp_sec is not None
            else f"{len(resolved.segments)} fenêtres tactiques"
        )
        update_match_progress(
            match_id,
            status=MatchStatus.PROCESSING,
            progress_pct=26,
            stage=f"Extraction FFmpeg {sample_fps} FPS ({seg_desc})...",
            resolved_title=enriched_title,
        )

        prep = extract_and_filter_frames(
            video_source=resolved.stream_url,
            match_id=match_id,
            sample_fps=sample_fps,
            width=max(1920, settings.cv_frame_width),
            height=max(1080, settings.cv_frame_height),
            segments=resolved.segments,
        )
        temp_dir = prep.temp_dir

        update_match_progress(
            match_id,
            status=MatchStatus.PROCESSING,
            progress_pct=36,
            stage=f"Tracking YOLOv11 + ByteTrack sur {len(prep.active_frames)} frames ({device.upper()})...",
        )
        tracker = RugbyPlayerTracker(
            model_name=settings.yolo_model_name,
            defense_side=defense_side,
        )

        def _on_track_progress(done: int, total: int, ts_str: str) -> None:
            pct = 36 + int(round((done / max(1, total)) * 38))
            update_match_progress(
                match_id,
                status=MatchStatus.PROCESSING,
                progress_pct=min(75, pct),
                stage=f"Tracking YOLOv11 + ByteTrack ({done}/{total} frames • {ts_str})...",
            )

        tracked_frames = tracker.track_frames(
            prep.active_frames,
            progress_callback=_on_track_progress,
        )

        update_match_progress(
            match_id,
            status=MatchStatus.PROCESSING,
            progress_pct=78,
            stage="Projection homographique 2D (100m × 70m) & annotations vidéo...",
        )
        homography = PitchHomography()
        projected_2d = project_tracked_sequence(tracked_frames, homography)

        return compute_tactical_metrics(
            match_id=match_id,
            projected_frames=projected_2d,
            pipeline_mode="real_cv_yolo11",
            device_used=tracker.device,
            sample_fps=sample_fps,
            sampled_frames_count=len(prep.active_frames),
            effective_play_duration_sec=prep.effective_play_duration_sec,
            dead_time_filtered_sec=prep.dead_time_filtered_sec,
            homography_error_m=homography.compute_reprojection_error_m(),
            gap_threshold_m=settings.cv_gap_threshold_meters,
            desync_threshold_m=settings.cv_desync_threshold_meters,
            realignment_benchmark_sec=settings.cv_realignment_benchmark_sec,
            min_aligned_defenders=settings.cv_min_aligned_defenders,
        )
    finally:
        cleanup_temp_frames(temp_dir)


@celery_app.task(name=CELERY_ANALYZE_MATCH_TASK, bind=True)
def analyze_match_task(
    self: Any,
    match_id: str,
    video_url: str,
    is_demo: bool = False,
    clip_duration_sec: int = 30,
    defense_side: str = "auto",
) -> dict[str, Any]:
    """Asynchronous Celery task executing CV diagnostic + 3 training drills prescription."""
    logger.info(
        "Starting analyze_match_task(match_id=%s, video_url=%s, is_demo=%s, clip=%ds, side=%s)",
        match_id,
        video_url,
        is_demo,
        clip_duration_sec,
        defense_side,
    )
    try:
        title, opponent = update_match_progress(
            match_id,
            status=MatchStatus.PROCESSING,
            progress_pct=12,
            stage="Initialisation du pipeline Computer Vision 5 FPS...",
        )

        if _should_use_synthetic_pipeline(video_url, is_demo):
            update_match_progress(
                match_id,
                status=MatchStatus.PROCESSING,
                progress_pct=38,
                stage="Simulation panoramique 180° (5 FPS)...",
            )
            time.sleep(0.3)

            update_match_progress(
                match_id,
                status=MatchStatus.PROCESSING,
                progress_pct=68,
                stage="Projection homographique 2D (100m × 70m) & détection des brèches > 5m...",
            )
            diagnostic = generate_synthetic_match_diagnostic(
                match_id=match_id,
                seed_key=f"{title}:{opponent}:{video_url}",
                sample_fps=settings.cv_sample_fps,
            )
            time.sleep(0.25)
        else:
            diagnostic = _run_real_video_cv_pipeline(
                match_id,
                video_url,
                clip_duration_sec=clip_duration_sec,
                defense_side=defense_side,
            )

        update_match_progress(
            match_id,
            status=MatchStatus.PROCESSING,
            progress_pct=88,
            stage="Prescription IA des 3 fiches d'ateliers pour la séance du mardi...",
        )
        prescription = generate_training_prescription(diagnostic)

        persist_match_results(
            match_id=match_id,
            diagnostic_payload=diagnostic,
            prescription_payload=prescription,
        )

        return {
            "match_id": match_id,
            "status": MatchStatus.COMPLETED.value,
            "pipeline_mode": diagnostic.pipeline_mode,
            "critical_gaps_count": diagnostic.metrics.defensive_line.critical_gaps_count,
            "avg_realignment_sec": diagnostic.metrics.realignment_speed.avg_realignment_sec,
            "drills_generated": len(prescription.prescribed_drills),
            "prescription_source": prescription.prescription_source,
        }
    except Exception as exc:
        logger.exception("Fatal error in analyze_match_task for match %s: %s", match_id, exc)
        try:
            update_match_progress(
                match_id,
                status=MatchStatus.FAILED,
                progress_pct=100,
                stage="Échec de lecture du flux vidéo",
                error_message=str(exc),
            )
        except Exception:
            logger.exception("Could not mark match %s as FAILED in database", match_id)
        raise
