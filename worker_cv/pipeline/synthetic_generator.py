"""Synthetic panoramic rugby match generator (--mock-video & demo/mock URLs)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from pipeline.homography import PitchHomography
from pipeline.metrics import compute_tactical_metrics, project_tracked_sequence
from pipeline.preprocessor import format_match_timestamp
from pipeline.tracker import RUGBY_ROLES_15, FrameTrackDetections, TrackedPersonPixel, detect_compute_device
from shared.contracts import DiagnosticMetricsPayload

# Realistic tactical match scenarios across an 80-minute rugby game
SCENARIO_BLUEPRINTS: list[dict[str, object]] = [
    {
        "match_sec": 375,
        "base_x": 38.0,
        "ruck_y": 24.0,
        "context": "lancement_apres_touche_40m",
        "gap_after_idx": 5,
        "gap_extra_m": 2.9,
        "desync_idx": -1,
        "desync_offset_m": 0.0,
        "realign_sec": 3.4,
    },
    {
        "match_sec": 862,  # 14:22
        "base_x": 19.5,
        "ruck_y": 34.0,
        "context": "pilonnage_axial_22m_defensifs",
        "gap_after_idx": 6,  # Between #10 and #12 in central 22m
        "gap_extra_m": 3.4,  # ~6.8m critical breach!
        "desync_idx": 7,
        "desync_offset_m": 1.9,
        "realign_sec": 5.2,
    },
    {
        "match_sec": 1240,
        "base_x": 46.0,
        "ruck_y": 48.0,
        "context": "sortie_melee_milieu_terrain",
        "gap_after_idx": 3,
        "gap_extra_m": 2.2,
        "desync_idx": 8,
        "desync_offset_m": 2.1,
        "realign_sec": 4.1,
    },
    {
        "match_sec": 1630,  # 27:10
        "base_x": 31.0,
        "ruck_y": 36.0,
        "context": "apres_ruck_enchainement_3_temps",
        "gap_after_idx": 4,
        "gap_extra_m": 2.5,
        "desync_idx": 2,
        "desync_offset_m": -2.2,  # Pillar lagging after tackle
        "realign_sec": 7.4,  # Critical slow realignment!
    },
    {
        "match_sec": 1995,
        "base_x": 54.0,
        "ruck_y": 18.0,
        "context": "relance_jeu_au_pied_champ_profond",
        "gap_after_idx": 8,
        "gap_extra_m": 2.3,
        "desync_idx": 9,
        "desync_offset_m": 1.8,
        "realign_sec": 5.6,
    },
    {
        "match_sec": 2285,  # 38:05
        "base_x": 48.5,
        "ruck_y": 14.0,
        "context": "renversement_grand_cote_fin_1ere_mt",
        "gap_after_idx": 1,  # Wide left channel breach ~6.1m
        "gap_extra_m": 2.8,
        "desync_idx": 5,
        "desync_offset_m": -1.7,
        "realign_sec": 5.8,
    },
    {
        "match_sec": 2740,
        "base_x": 42.0,
        "ruck_y": 39.0,
        "context": "premier_temps_apres_coup_envoi",
        "gap_after_idx": -1,
        "gap_extra_m": 0.0,
        "desync_idx": -1,
        "desync_offset_m": 0.0,
        "realign_sec": 3.0,
    },
    {
        "match_sec": 3100,  # 51:40
        "base_x": 28.0,
        "ruck_y": 44.0,
        "context": "montee_pointe_isolee_second_centre",
        "gap_after_idx": 7,
        "gap_extra_m": 2.4,
        "desync_idx": 8,  # #13 shooter rushing +2.4m out of line
        "desync_offset_m": 2.4,
        "realign_sec": 4.5,
    },
    {
        "match_sec": 3560,
        "base_x": 35.0,
        "ruck_y": 29.0,
        "context": "sequence_longue_4_temps_axe",
        "gap_after_idx": 5,
        "gap_extra_m": 2.1,
        "desync_idx": 3,
        "desync_offset_m": -1.8,
        "realign_sec": 5.3,
    },
    {
        "match_sec": 3980,  # 66:20
        "base_x": 23.0,
        "ruck_y": 52.0,
        "context": "fatigue_65e_renversement_couloir_15m",
        "gap_after_idx": 9,
        "gap_extra_m": 2.7,
        "desync_idx": 4,
        "desync_offset_m": -1.9,
        "realign_sec": 6.6,
    },
    {
        "match_sec": 4340,
        "base_x": 41.0,
        "ruck_y": 33.0,
        "context": "transition_turnover_milieu_terrain",
        "gap_after_idx": 4,
        "gap_extra_m": 2.0,
        "desync_idx": 6,
        "desync_offset_m": 1.7,
        "realign_sec": 4.7,
    },
    {
        "match_sec": 4635,  # 77:15
        "base_x": 16.5,
        "ruck_y": 37.0,
        "context": "defense_ligne_22m_fin_de_match",
        "gap_after_idx": 5,
        "gap_extra_m": 2.6,
        "desync_idx": 1,
        "desync_offset_m": -2.0,
        "realign_sec": 6.1,
    },
]

# Jersey order from left touchline (Y~6m) to right touchline (Y~64m) for 12 first-curtain defenders
FIRST_CURTAIN_JERSEYS: list[int] = [11, 6, 1, 2, 4, 5, 3, 8, 9, 10, 12, 13]
BACKFIELD_JERSEYS: list[tuple[int, float, float]] = [
    (15, -13.5, 35.0),  # Fullback #15 pendulum center
    (14, -10.5, 62.5),  # Blind/wide right wing #14 cover
    (7, -11.0, 14.0),   # Sweeping openside/cover
]
ATTACK_FORMATION_JERSEYS: list[tuple[int, float, float]] = [
    (9, 1.8, 0.0),      # Scrum-half at ruck
    (1, 3.2, -5.0),
    (2, 3.5, -2.5),
    (3, 3.4, 3.0),
    (4, 4.8, -8.5),
    (5, 4.5, 6.0),
    (6, 5.2, -16.0),
    (7, 5.0, 11.0),
    (8, 5.6, 14.5),
    (10, 6.8, 8.5),     # Fly-half launching play
    (12, 8.4, 15.5),    # Inside center targeting gap
    (13, 9.6, 23.0),    # Outside center
    (11, 10.5, -24.0),
    (14, 10.8, 29.5),
    (15, 11.5, 19.0),   # Fullback hitting line in support
]


def _build_frame_detections_from_metric_targets(
    homography: PitchHomography,
    frame_index: int,
    match_second: float,
    is_fixation: bool,
    context: str,
    ruck_xy: tuple[float, float],
    ball_xy: tuple[float, float],
    defender_coords: list[tuple[int, float, float]],
    attacker_coords: list[tuple[int, float, float]],
) -> FrameTrackDetections:
    """
    Convert ground-truth metric positions into panoramic camera pixels via inverse homography,
    so the downstream pipeline runs the genuine cv2.perspectiveTransform forward projection.
    """
    all_xy = [ball_xy, ruck_xy] + [(x, y) for _, x, y in defender_coords] + [
        (x, y) for _, x, y in attacker_coords
    ]
    pixels_uv = homography.meters_to_pixels(all_xy)

    ball_uv = (float(pixels_uv[0, 0]), float(pixels_uv[0, 1]))
    ruck_uv = (float(pixels_uv[1, 0]), float(pixels_uv[1, 1]))

    players_px: list[TrackedPersonPixel] = []
    cursor = 2
    for j_num, _, _ in defender_coords:
        u, v = float(pixels_uv[cursor, 0]), float(pixels_uv[cursor, 1])
        cursor += 1
        players_px.append(
            TrackedPersonPixel(
                track_id=100 + j_num,
                jersey_number=j_num,
                role=RUGBY_ROLES_15[j_num],
                team="defense",
                foot_u=u,
                foot_v=v,
                confidence=0.94,
            )
        )

    for j_num, _, _ in attacker_coords:
        u, v = float(pixels_uv[cursor, 0]), float(pixels_uv[cursor, 1])
        cursor += 1
        players_px.append(
            TrackedPersonPixel(
                track_id=200 + j_num,
                jersey_number=j_num,
                role=RUGBY_ROLES_15[j_num],
                team="attack",
                foot_u=u,
                foot_v=v,
                confidence=0.92,
            )
        )

    return FrameTrackDetections(
        frame_index=frame_index,
        match_second=match_second,
        timestamp_str=format_match_timestamp(match_second),
        is_fixation_point=is_fixation,
        phase_context=context,
        ball_uv=ball_uv,
        ruck_uv=ruck_uv,
        players=players_px,
    )


def generate_synthetic_match_diagnostic(
    match_id: str,
    seed_key: str = "demo-veo-match",
    sample_fps: int = 5,
) -> DiagnosticMetricsPayload:
    """
    Simulate a complete 80-minute rugby match (35m40s effective play at 5 FPS),
    projecting panoramic camera detections through OpenCV PitchHomography and
    evaluating them with the real geometric tactical metrics engine.
    """
    digest = hashlib.sha256(f"{match_id}:{seed_key}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:4], "little")
    rng = np.random.default_rng(seed_int)

    homography = PitchHomography()
    reproj_err = homography.compute_reprojection_error_m()
    tracked_frames: list[FrameTrackDetections] = []

    frame_counter = 0
    dt = 1.0 / float(sample_fps)

    for bp in SCENARIO_BLUEPRINTS:
        start_sec = float(bp["match_sec"]) + float(rng.integers(-6, 7))
        base_x = float(bp["base_x"]) + float(rng.uniform(-1.2, 1.2))
        ruck_y = float(bp["ruck_y"]) + float(rng.uniform(-1.5, 1.5))
        context = str(bp["context"])
        gap_idx = int(bp["gap_after_idx"])
        gap_extra = float(bp["gap_extra_m"]) + float(rng.uniform(-0.15, 0.25))
        desync_idx = int(bp["desync_idx"])
        desync_off = float(bp["desync_offset_m"])
        target_realign_sec = max(2.6, float(bp["realign_sec"]) + float(rng.uniform(-0.2, 0.25)))

        realign_steps = max(4, int(round(target_realign_sec * sample_fps)))
        total_phase_steps = realign_steps + 3

        for step in range(total_phase_steps):
            t_sec = round(start_sec + step * dt, 2)
            is_fixation = step == 0
            # Progress factor from 0.0 (disorganized post-ruck) to 1.0 (reformed line)
            progress = min(1.0, step / float(realign_steps))

            # Build 12 first-curtain defenders across Y in [6.5m .. 63.5m]
            def_coords: list[tuple[int, float, float]] = []
            current_y = float(np.clip(6.5 + rng.uniform(-0.4, 0.4), 3.0, 12.0))

            for idx, j_num in enumerate(FIRST_CURTAIN_JERSEYS):
                if idx > 0:
                    base_step_y = 3.75 + float(rng.uniform(-0.22, 0.25))
                    # Breach manifests prior to full reformation or on peak launch frame
                    if (idx - 1) == gap_idx and step <= max(2, realign_steps - 1):
                        base_step_y += gap_extra * (1.0 - 0.35 * progress)
                    current_y = min(67.5, current_y + base_step_y)

                # During early realignment (progress < 1.0), interior tackle players lag behind
                realign_lag = 0.0
                if progress < 1.0 and idx in (2, 3, 4, 5):
                    realign_lag = -2.6 * (1.0 - progress)

                dogleg = 0.0
                if idx == desync_idx and step == max(2, realign_steps // 2):
                    dogleg = desync_off

                jitter_x = float(rng.uniform(-0.28, 0.28)) * (1.3 - 0.5 * progress)
                px = float(np.clip(base_x + realign_lag + dogleg + jitter_x, 4.0, 94.0))
                def_coords.append((j_num, px, current_y))

            # Add 3 backfield pendulum defenders (#15, #14, #7 cover)
            for j_num, dx_back, y_anchor in BACKFIELD_JERSEYS:
                bx = float(np.clip(base_x + dx_back + rng.uniform(-0.5, 0.5), 1.5, 92.0))
                by = float(np.clip(y_anchor + rng.uniform(-1.5, 1.5), 3.0, 67.0))
                def_coords.append((j_num, bx, by))

            # Build 15 attacking players launching off the ruck
            att_coords: list[tuple[int, float, float]] = []
            for j_num, dx_att, dy_att in ATTACK_FORMATION_JERSEYS:
                ax = float(np.clip(base_x + dx_att - 0.35 * step * dt, 5.0, 97.0))
                ay = float(np.clip(ruck_y + dy_att, 2.5, 67.5))
                att_coords.append((j_num, ax, ay))

            ball_x = float(np.clip(base_x + 2.2 + min(4.5, step * 0.45), 4.0, 96.0))
            ball_y = float(np.clip(ruck_y + min(14.0, step * 1.15), 4.0, 66.0))

            tracked_frames.append(
                _build_frame_detections_from_metric_targets(
                    homography=homography,
                    frame_index=frame_counter,
                    match_second=t_sec,
                    is_fixation=is_fixation,
                    context=context,
                    ruck_xy=(round(base_x + 1.2, 2), round(ruck_y, 2)),
                    ball_xy=(round(ball_x, 2), round(ball_y, 2)),
                    defender_coords=def_coords,
                    attacker_coords=att_coords,
                )
            )
            frame_counter += 1

    projected_2d = project_tracked_sequence(tracked_frames, homography)
    effective_sec = int(2110 + int(rng.integers(-45, 65)))
    sampled_total = effective_sec * sample_fps
    dead_sec = max(1800, 4800 - effective_sec)

    return compute_tactical_metrics(
        match_id=match_id,
        projected_frames=projected_2d,
        pipeline_mode="synthetic_homography_sim",
        device_used=detect_compute_device(),
        sample_fps=sample_fps,
        sampled_frames_count=sampled_total,
        effective_play_duration_sec=effective_sec,
        dead_time_filtered_sec=dead_sec,
        homography_error_m=max(0.08, reproj_err),
    )


def main() -> int:
    """CLI entrypoint supporting `--mock-video` for standalone synthetic match validation."""
    parser = argparse.ArgumentParser(
        description="DrillPulse Synthetic Rugby Match CV & Prescription Simulator"
    )
    parser.add_argument(
        "--mock-video",
        action="store_true",
        help="Run a complete synthetic 80-min rugby match through 2D homography, metrics & drill prescription",
    )
    parser.add_argument(
        "--match-id",
        default="mock-cli-match-001",
        help="Match identifier used for deterministic trajectory seeding",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional output file path to write JSON bundle",
    )
    args = parser.parse_args()

    if not args.mock_video:
        parser.print_help()
        return 0

    from pipeline.prescriber import generate_training_prescription

    diagnostic = generate_synthetic_match_diagnostic(
        match_id=args.match_id,
        seed_key=args.match_id,
    )
    prescription = generate_training_prescription(diagnostic)

    bundle = {
        "diagnostic": diagnostic.model_dump(mode="json"),
        "prescription": prescription.model_dump(mode="json"),
    }
    formatted = json.dumps(bundle, ensure_ascii=False, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(formatted, encoding="utf-8")
        print(f"Wrote mock match analysis to {out_path}")
    else:
        print(formatted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
