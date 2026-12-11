"""Geometric rugby defensive curtain spacing, ruck-pack deduplication, realignment metrics & HD annotated overlays."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from pipeline.homography import PitchHomography, classify_pitch_zone
from pipeline.tracker import FrameTrackDetections, OfficialPersonPixel, TrackedPersonPixel
from shared.constants import (
    DEFAULT_DESYNC_THRESHOLD_M,
    DEFAULT_GAP_THRESHOLD_M,
    DEFAULT_MIN_ALIGNED_DEFENDERS,
    DEFAULT_REALIGNMENT_BENCHMARK_SEC,
)
from shared.contracts import (
    BreachZone2D,
    DefensiveGapEvent,
    DefensiveLineMetrics,
    DesyncRushEvent,
    DiagnosticMetricsPayload,
    MatchMetricsBundle,
    PitchSnapshot2D,
    PlayerNode2D,
    RealignmentSpeedMetrics,
    SlowRealignmentPhase,
)


@dataclass
class ProjectedFrame2D:
    """Single 5 FPS frame after projecting camera pixels onto the 100m x 70m metric pitch."""

    frame_index: int
    match_second: float
    timestamp_str: str
    is_fixation_point: bool
    phase_context: str
    ball_xy: tuple[float, float]
    ruck_xy: tuple[float, float]
    players: list[PlayerNode2D]
    raw_pixels: dict[tuple[str, int], TrackedPersonPixel] | None = None
    frame_path: Path | None = None
    officials: list[OfficialPersonPixel] = field(default_factory=list)
    near_touchline_ab: tuple[float, float] | None = None
    defense_kit_hex: str | None = None
    attack_kit_hex: str | None = None
    is_active_play: bool = True


def project_tracked_sequence(
    tracked_frames: list[FrameTrackDetections],
    homography: PitchHomography,
) -> list[ProjectedFrame2D]:
    """Apply camera-pan-rectified OpenCV perspectiveTransform across all tracked frames."""
    projected_frames: list[ProjectedFrame2D] = []

    for frame in tracked_frames:
        active_h = frame.frame_homography if frame.frame_homography is not None else homography
        anchor_uv = [frame.ball_uv, frame.ruck_uv]
        anchor_xy = active_h.pixels_to_meters(anchor_uv)
        ball_xy = (round(float(anchor_xy[0, 0]), 2), round(float(anchor_xy[0, 1]), 2))
        ruck_xy = (round(float(anchor_xy[1, 0]), 2), round(float(anchor_xy[1, 1]), 2))

        player_nodes: list[PlayerNode2D] = []
        raw_map: dict[tuple[str, int], TrackedPersonPixel] = {}
        if frame.players:
            uv_list = [(p.foot_u, p.foot_v) for p in frame.players]
            xy_arr = active_h.pixels_to_meters(uv_list)
            for p_raw, (x_m, y_m) in zip(frame.players, xy_arr):
                raw_map[(p_raw.team, p_raw.jersey_number)] = p_raw
                player_nodes.append(
                    PlayerNode2D(
                        track_id=p_raw.track_id,
                        jersey_number=p_raw.jersey_number,
                        role=p_raw.role,
                        team=p_raw.team,
                        x=round(float(x_m), 2),
                        y=round(float(y_m), 2),
                    )
                )

        projected_frames.append(
            ProjectedFrame2D(
                frame_index=frame.frame_index,
                match_second=frame.match_second,
                timestamp_str=frame.timestamp_str,
                is_fixation_point=frame.is_fixation_point,
                phase_context=frame.phase_context,
                ball_xy=ball_xy,
                ruck_xy=ruck_xy,
                players=player_nodes,
                raw_pixels=raw_map,
                frame_path=frame.frame_path,
                officials=list(frame.officials),
                near_touchline_ab=frame.near_touchline_ab,
                defense_kit_hex=frame.defense_kit_hex,
                attack_kit_hex=frame.attack_kit_hex,
                is_active_play=frame.is_active_play,
            )
        )

    return projected_frames


def _render_annotated_frame_data_url(
    p_frame: ProjectedFrame2D,
    players: list[PlayerNode2D],
    breaches: list[BreachZone2D],
) -> str | None:
    """Render crisp 960x540 HD Veo snapshot with YOLOv11 boxes, ARB officials, touchline & breach lines."""
    if p_frame.frame_path is None or not p_frame.frame_path.is_file() or not p_frame.raw_pixels:
        return None

    img = cv2.imread(str(p_frame.frame_path))
    if img is None:
        return None

    h_img, w_img = img.shape[:2]
    scale = w_img / 1280.0
    box_thick = max(2, int(round(2.2 * scale)))
    line_thick = max(2, int(round(2.6 * scale)))
    font_scale = 0.44 * scale

    # 1. Draw detected near white touchline boundary (shows off-field filtering line)
    if p_frame.near_touchline_ab is not None:
        s_t, b_t = p_frame.near_touchline_ab
        y0_t = int(round(b_t))
        y1_t = int(round(s_t * w_img + b_t))
        cv2.line(img, (0, y0_t), (w_img, y1_t), (60, 215, 250), max(1, int(round(1.6 * scale))), cv2.LINE_AA)

    # 2. Draw first-curtain polyline across connected defenders on the real grass
    curtain_nodes = sorted(
        [p for p in players if p.team == "defense" and p.in_first_curtain],
        key=lambda p: p.y,
    )
    for idx in range(len(curtain_nodes) - 1):
        n1, n2 = curtain_nodes[idx], curtain_nodes[idx + 1]
        if float(np.hypot(n2.x - n1.x, n2.y - n1.y)) <= 14.5:
            r1 = p_frame.raw_pixels.get(("defense", n1.jersey_number))
            r2 = p_frame.raw_pixels.get(("defense", n2.jersey_number))
            if r1 and r2:
                cv2.line(
                    img,
                    (int(round(r1.foot_u)), int(round(r1.foot_v))),
                    (int(round(r2.foot_u)), int(round(r2.foot_v))),
                    (94, 197, 34),
                    line_thick,
                    cv2.LINE_AA,
                )

    # 3. Draw red breach distance vectors directly between separated defenders' feet
    for b in breaches:
        left_px = p_frame.raw_pixels.get(("defense", b.left_defender_number))
        right_px = p_frame.raw_pixels.get(("defense", b.right_defender_number))
        if left_px and right_px:
            pt1 = (int(round(left_px.foot_u)), int(round(left_px.foot_v)))
            pt2 = (int(round(right_px.foot_u)), int(round(right_px.foot_v)))
            cv2.line(img, pt1, pt2, (65, 65, 248), line_thick + 1, cv2.LINE_AA)
            mx = (pt1[0] + pt2[0]) // 2
            my = (pt1[1] + pt2[1]) // 2
            lbl = f"{b.gap_meters:.1f}m"
            pw = int(round(36 * scale))
            ph = int(round(14 * scale))
            cv2.rectangle(img, (mx - pw, my - ph), (mx + pw, my + ph), (20, 15, 95), -1)
            cv2.rectangle(img, (mx - pw, my - ph), (mx + pw, my + ph), (80, 80, 250), max(1, box_thick - 1))
            cv2.putText(
                img,
                lbl,
                (mx - int(round(27 * scale)), my + int(round(5 * scale))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52 * scale,
                (240, 240, 255),
                max(1, int(round(1.6 * scale))),
                cv2.LINE_AA,
            )

    # 4. Draw match officials (referee / touch judge) in violet ("ARB") so coach sees they are excluded
    for off in p_frame.officials:
        ox1, oy1, ox2, oy2 = [int(round(v)) for v in off.bbox_xyxy]
        col_ref = (235, 110, 225)  # Magenta-violet BGR
        cv2.rectangle(img, (ox1, oy1), (ox2, oy2), col_ref, max(1, box_thick - 1))
        tw = int(round(36 * scale))
        th = int(round(18 * scale))
        cv2.rectangle(img, (ox1, max(0, oy1 - th)), (ox1 + tw, oy1), col_ref, -1)
        cv2.putText(
            img,
            off.label,
            (ox1 + 3, max(int(round(13 * scale)), oy1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40 * scale,
            (20, 10, 25),
            max(1, int(round(1.3 * scale))),
            cv2.LINE_AA,
        )

    # 5. Draw YOLOv11 player bounding boxes & ID tags (D1..DN vs A1..AN)
    for node in players:
        raw = p_frame.raw_pixels.get((node.team, node.jersey_number))
        if raw is None or raw.bbox_xyxy is None:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in raw.bbox_xyxy]
        if node.team == "attack":
            color_bgr = (248, 189, 56)  # Sky blue
            tag = f"A{node.jersey_number}"
        elif not node.in_first_curtain:
            color_bgr = (165, 210, 45)  # Teal-emerald (pack support / backfield cover)
            tag = f"D{node.jersey_number}"
        elif node.is_breach_edge:
            color_bgr = (68, 68, 239)   # Coral red
            tag = f"D{node.jersey_number}"
        elif node.is_desync:
            color_bgr = (11, 158, 245)  # Amber
            tag = f"D{node.jersey_number}"
        else:
            color_bgr = (94, 197, 34)   # Emerald
            tag = f"D{node.jersey_number}"

        cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, box_thick)
        tw = int(round((30 if len(tag) <= 2 else 38) * scale))
        th = int(round(18 * scale))
        cv2.rectangle(img, (x1, max(0, y1 - th)), (x1 + tw, y1), color_bgr, -1)
        cv2.putText(
            img,
            tag,
            (x1 + 3, max(int(round(13 * scale)), y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (12, 18, 12),
            max(1, int(round(1.4 * scale))),
            cv2.LINE_AA,
        )

    resized = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return None
    b64_str = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64_str}"


def _analyze_single_frame_curtain(
    p_frame: ProjectedFrame2D,
    gap_threshold_m: float,
    desync_threshold_m: float,
    dedup_lateral_pack: bool = True,
) -> tuple[float, list[float], list[BreachZone2D], list[PlayerNode2D], int, int]:
    """
    Evaluate first-curtain defensive alignment on one frame:
    - Automatically orients forward/lagging offset toward the attacking side (`attack_side_sign`)
    - Deduplicates depth-stacked forwards inside rucks/lineouts (`|dy| < 1.55m`) on real video so
      every player remains visible without creating artificial zig-zags inside packs.
    """
    defenders = [p for p in p_frame.players if p.team == "defense"]
    attackers = [p for p in p_frame.players if p.team == "attack"]

    if len(defenders) < 3:
        return 45.0, [], [], p_frame.players, len(defenders), len(defenders)

    rough_median_x = float(np.median([d.x for d in defenders]))
    if attackers:
        med_att_x = float(np.median([a.x for a in attackers]))
        attack_side_sign = 1.0 if med_att_x >= rough_median_x else -1.0
    else:
        attack_side_sign = 1.0

    band_candidates: list[PlayerNode2D] = []
    backfield: list[PlayerNode2D] = []
    for d in defenders:
        if abs(d.x - rough_median_x) <= 7.0:
            band_candidates.append(d)
        else:
            role_bf = "Couverture Champ Profond" if "Rideau" in d.role else d.role
            backfield.append(
                d.model_copy(
                    update={
                        "in_first_curtain": False,
                        "role": role_bf,
                        "line_offset_m": round((d.x - rough_median_x) * attack_side_sign, 2),
                    }
                )
            )

    if len(band_candidates) < 3:
        sorted_by_dist = sorted(defenders, key=lambda d: abs(d.x - rough_median_x))
        band_candidates = sorted_by_dist[: min(8, len(defenders))]
        curtain_ids = {d.track_id for d in band_candidates}
        backfield = [
            d.model_copy(update={"in_first_curtain": False})
            for d in defenders
            if d.track_id not in curtain_ids
        ]

    curtain_sorted_y = sorted(band_candidates, key=lambda d: d.y)

    # Deduplicate forwards stacked depth-wise in the same narrow 1.55m lateral ruck/lineout channel
    deduped_curtain: list[PlayerNode2D] = []
    if dedup_lateral_pack and len(curtain_sorted_y) >= 4:
        for d in curtain_sorted_y:
            if not deduped_curtain:
                deduped_curtain.append(d)
                continue
            prev = deduped_curtain[-1]
            if abs(d.y - prev.y) < 1.55:
                # Keep front-most defender facing attack in 1st curtain; move deeper forward to Pack support
                d_front = d.x * attack_side_sign
                prev_front = prev.x * attack_side_sign
                if d_front > prev_front:
                    demoted = prev.model_copy(
                        update={
                            "in_first_curtain": False,
                            "is_breach_edge": False,
                            "is_desync": False,
                            "role": "Soutien Ruck / Pack",
                        }
                    )
                    backfield.append(demoted)
                    deduped_curtain[-1] = d
                else:
                    demoted = d.model_copy(
                        update={
                            "in_first_curtain": False,
                            "is_breach_edge": False,
                            "is_desync": False,
                            "role": "Soutien Ruck / Pack",
                        }
                    )
                    backfield.append(demoted)
            else:
                deduped_curtain.append(d)
    else:
        deduped_curtain = curtain_sorted_y

    median_line_x = round(float(np.median([d.x for d in deduped_curtain])), 2)

    filtered_curtain: list[PlayerNode2D] = []
    for d in deduped_curtain:
        signed_offset = round((d.x - median_line_x) * attack_side_sign, 2)
        if abs(signed_offset) > 6.5 and len(deduped_curtain) > 3:
            backfield.append(
                d.model_copy(
                    update={
                        "in_first_curtain": False,
                        "is_breach_edge": False,
                        "is_desync": False,
                        "line_offset_m": signed_offset,
                    }
                )
            )
        else:
            filtered_curtain.append(d)

    breach_member_keys: set[tuple[int, int]] = set()
    spacings: list[float] = []
    breaches: list[BreachZone2D] = []

    for idx in range(len(filtered_curtain) - 1):
        left_d = filtered_curtain[idx]
        right_d = filtered_curtain[idx + 1]
        dist = float(np.hypot(right_d.x - left_d.x, right_d.y - left_d.y))
        if dist > 14.5:
            continue
        spacings.append(dist)
        if dist > gap_threshold_m:
            breach_member_keys.add((left_d.track_id, left_d.jersey_number))
            breach_member_keys.add((right_d.track_id, right_d.jersey_number))
            mid_x = round(0.5 * (left_d.x + right_d.x), 2)
            mid_y = 0.5 * (left_d.y + right_d.y)
            breaches.append(
                BreachZone2D(
                    left_defender_number=left_d.jersey_number,
                    right_defender_number=right_d.jersey_number,
                    x_center=mid_x,
                    left_x=round(left_d.x, 2),
                    right_x=round(right_d.x, 2),
                    y_start=round(left_d.y, 2),
                    y_end=round(right_d.y, 2),
                    gap_meters=round(dist, 2),
                    zone_label=classify_pitch_zone(mid_x, mid_y),
                )
            )

    enriched_curtain: list[PlayerNode2D] = []
    aligned_within_tolerance = 0
    for d in filtered_curtain:
        signed_offset = round((d.x - median_line_x) * attack_side_sign, 2)
        is_desync = abs(signed_offset) > desync_threshold_m
        if not is_desync:
            aligned_within_tolerance += 1
        enriched_curtain.append(
            d.model_copy(
                update={
                    "in_first_curtain": True,
                    "is_breach_edge": (d.track_id, d.jersey_number) in breach_member_keys,
                    "is_desync": is_desync,
                    "line_offset_m": signed_offset,
                }
            )
        )

    all_players = enriched_curtain + backfield + attackers
    return (
        median_line_x,
        spacings,
        breaches,
        all_players,
        aligned_within_tolerance,
        len(enriched_curtain),
    )


def compute_tactical_metrics(
    match_id: str,
    projected_frames: list[ProjectedFrame2D],
    *,
    pipeline_mode: Literal["real_cv_yolo11", "synthetic_homography_sim"],
    device_used: str,
    sample_fps: int = 5,
    sampled_frames_count: int = 10700,
    effective_play_duration_sec: int = 2140,
    dead_time_filtered_sec: int = 2660,
    homography_error_m: float = 0.14,
    gap_threshold_m: float = DEFAULT_GAP_THRESHOLD_M,
    desync_threshold_m: float = DEFAULT_DESYNC_THRESHOLD_M,
    realignment_benchmark_sec: float = DEFAULT_REALIGNMENT_BENCHMARK_SEC,
    min_aligned_defenders: int = DEFAULT_MIN_ALIGNED_DEFENDERS,
) -> DiagnosticMetricsPayload:
    """
    Compute complete rugby defensive curtain & collective realignment diagnostic
    from rectified 2D metric trajectories, including HD annotated real Veo video snapshots.
    """
    is_real_cv = pipeline_mode == "real_cv_yolo11"
    has_active_open_play = any(pf.is_active_play for pf in projected_frames)

    all_spacings: list[float] = []
    gap_candidates: list[tuple[DefensiveGapEvent, PitchSnapshot2D, ProjectedFrame2D]] = []
    desync_candidates: list[tuple[DesyncRushEvent, PitchSnapshot2D, ProjectedFrame2D]] = []
    realignment_phases: list[tuple[SlowRealignmentPhase, PitchSnapshot2D, ProjectedFrame2D]] = []

    active_fixation_start: ProjectedFrame2D | None = None
    active_fixation_worst_snapshot: tuple[ProjectedFrame2D, float, list[PlayerNode2D], list[BreachZone2D]] | None = None
    last_gap_bucket = -9999
    last_desync_bucket = -9999
    prev_match_sec = -9999.0

    time_span = (
        projected_frames[-1].match_second - projected_frames[0].match_second
        if len(projected_frames) >= 2
        else 0.0
    )
    gap_dedup_sec = 4 if time_span <= 120.0 else 12
    desync_dedup_sec = 5 if time_span <= 120.0 else 15

    for idx_f, p_frame in enumerate(projected_frames):
        # Reset realignment stopwatch cleanly across discontinuous multi-window segment cuts
        is_cut = (p_frame.match_second - prev_match_sec) > 1.8
        prev_match_sec = p_frame.match_second
        if is_cut:
            active_fixation_start = None
            active_fixation_worst_snapshot = None

        (
            median_x,
            spacings,
            breaches,
            enriched_players,
            aligned_count,
            curtain_count,
        ) = _analyze_single_frame_curtain(
            p_frame,
            gap_threshold_m=gap_threshold_m,
            desync_threshold_m=desync_threshold_m,
            dedup_lateral_pack=is_real_cv,
        )

        # Skip static set-piece stoppages when clip contains active open-play sequences
        allow_for_events = p_frame.is_active_play or (not has_active_open_play)
        if allow_for_events:
            all_spacings.extend(spacings)

        sec_int = int(round(p_frame.match_second))
        phase_kind: Literal["open_play", "set_piece"] = (
            "open_play" if p_frame.is_active_play else "set_piece"
        )

        # 1. Track critical spacing breaches (> 5.0m) during active play
        if allow_for_events and breaches and abs(sec_int - last_gap_bucket) >= gap_dedup_sec:
            worst_b = max(breaches, key=lambda b: b.gap_meters)
            snap_id = f"snap-gap-{sec_int}"
            last_gap_bucket = sec_int

            def_pair = (
                f"D{worst_b.left_defender_number} ↔ D{worst_b.right_defender_number}"
                if is_real_cv
                else f"#{worst_b.left_defender_number} ↔ #{worst_b.right_defender_number}"
            )
            gap_event = DefensiveGapEvent(
                timestamp=p_frame.timestamp_str,
                match_second=sec_int,
                gap_meters=worst_b.gap_meters,
                zone=worst_b.zone_label,
                defenders_involved=def_pair,
                snapshot_id=snap_id,
            )
            snapshot = PitchSnapshot2D(
                snapshot_id=snap_id,
                timestamp=p_frame.timestamp_str,
                match_second=sec_int,
                event_type="critical_gap",
                headline=f"Brèche critique de {worst_b.gap_meters:.1f} m ({def_pair})",
                tactical_note=(
                    f"Intervalle ouvert de {worst_b.gap_meters:.1f} m entre {def_pair} "
                    f"dans la zone {worst_b.zone_label.replace('_', ' ')} "
                    f"({curtain_count} joueurs au 1er rideau • seuil {gap_threshold_m:.1f} m)."
                ),
                zone=worst_b.zone_label,
                ball_x=p_frame.ball_xy[0],
                ball_y=p_frame.ball_xy[1],
                ruck_x=p_frame.ruck_xy[0],
                ruck_y=p_frame.ruck_xy[1],
                median_line_x=median_x,
                severity_value=worst_b.gap_meters,
                severity_unit="m",
                players=enriched_players,
                breaches=breaches,
                defense_kit_hex=p_frame.defense_kit_hex,
                attack_kit_hex=p_frame.attack_kit_hex,
                officials_count=len(p_frame.officials),
                phase_type=phase_kind,
            )
            gap_candidates.append((gap_event, snapshot, p_frame))

        # 2. Track desynchronized rushes / dog-legs (> 1.5m forward/lag offset)
        desync_defenders = [
            p for p in enriched_players if p.team == "defense" and p.in_first_curtain and p.is_desync
        ]
        if allow_for_events and desync_defenders and abs(sec_int - last_desync_bucket) >= desync_dedup_sec:
            worst_d = max(desync_defenders, key=lambda d: abs(d.line_offset_m))
            snap_id = f"snap-desync-{sec_int}"
            last_desync_bucket = sec_int
            direction: Literal["rush_ahead", "lag_behind"] = (
                "rush_ahead" if worst_d.line_offset_m > 0 else "lag_behind"
            )
            dir_fr = "Montée isolée en pointe" if direction == "rush_ahead" else "Retard d'alignement rideau"
            zone_d = classify_pitch_zone(worst_d.x, worst_d.y)
            p_tag = f"D{worst_d.jersey_number}" if is_real_cv else f"#{worst_d.jersey_number}"

            d_event = DesyncRushEvent(
                timestamp=p_frame.timestamp_str,
                match_second=sec_int,
                offset_meters=round(abs(worst_d.line_offset_m), 2),
                direction=direction,
                defender_label=f"{p_tag} ({worst_d.role})",
                zone=zone_d,
                snapshot_id=snap_id,
            )
            d_snap = PitchSnapshot2D(
                snapshot_id=snap_id,
                timestamp=p_frame.timestamp_str,
                match_second=sec_int,
                event_type="desync_rush",
                headline=f"{dir_fr} ({worst_d.line_offset_m:+.1f} m) — {p_tag}",
                tactical_note=(
                    f"Le défenseur {p_tag} ({worst_d.role}) présente un décalage longitudinal "
                    f"de {worst_d.line_offset_m:+.1f} m face à l'attaque (ligne médiane à {median_x:.1f} m)."
                ),
                zone=zone_d,
                ball_x=p_frame.ball_xy[0],
                ball_y=p_frame.ball_xy[1],
                ruck_x=p_frame.ruck_xy[0],
                ruck_y=p_frame.ruck_xy[1],
                median_line_x=median_x,
                severity_value=round(abs(worst_d.line_offset_m), 2),
                severity_unit="m",
                players=enriched_players,
                breaches=breaches,
                defense_kit_hex=p_frame.defense_kit_hex,
                attack_kit_hex=p_frame.attack_kit_hex,
                officials_count=len(p_frame.officials),
                phase_type=phase_kind,
            )
            desync_candidates.append((d_event, d_snap, p_frame))

        # 3. Chronometer collective realignment speed after genuine ruck fixation
        is_next_cut = (
            idx_f == len(projected_frames) - 1
            or (projected_frames[idx_f + 1].match_second - p_frame.match_second) > 1.8
        )
        should_open_fixation = p_frame.is_fixation_point or (
            active_fixation_start is None and allow_for_events and curtain_count >= 3 and aligned_count < curtain_count
        )

        if should_open_fixation and active_fixation_start is None:
            active_fixation_start = p_frame
            active_fixation_worst_snapshot = (p_frame, median_x, enriched_players, breaches)
        elif active_fixation_start is not None:
            elapsed = round(p_frame.match_second - active_fixation_start.match_second, 2)
            if elapsed <= 0.0 or elapsed > 12.0 or (not allow_for_events and elapsed < 1.6):
                active_fixation_start = None
                active_fixation_worst_snapshot = None
                continue

            if 0.8 <= elapsed <= 3.0:
                active_fixation_worst_snapshot = (p_frame, median_x, enriched_players, breaches)

            required_aligned = min(
                min_aligned_defenders,
                max(3, int(round(curtain_count * 0.75))),
            )
            max_frame_gap = max(spacings) if spacings else 0.0
            is_reformed = (
                curtain_count >= 3
                and aligned_count >= required_aligned
                and max_frame_gap <= (gap_threshold_m + 0.75)
            )
            next_ruck_arrived = p_frame.is_fixation_point and elapsed >= 2.0

            if (elapsed >= 1.2 and (is_reformed or next_ruck_arrived)) or (
                is_next_cut and elapsed >= 1.8 and allow_for_events
            ):
                fix_sec = int(round(active_fixation_start.match_second))
                snap_id = f"snap-realign-{fix_sec}"
                zone_r = classify_pitch_zone(
                    active_fixation_start.ruck_xy[0], active_fixation_start.ruck_xy[1]
                )
                snap_source = active_fixation_worst_snapshot or (
                    p_frame,
                    median_x,
                    enriched_players,
                    breaches,
                )
                sf, smed, splayers, sbreaches = snap_source
                aligned_n = max(aligned_count, required_aligned)

                r_phase = SlowRealignmentPhase(
                    timestamp=active_fixation_start.timestamp_str,
                    match_second=fix_sec,
                    duration_sec=elapsed,
                    aligned_defenders_count=aligned_n,
                    context=active_fixation_start.phase_context,
                    zone=zone_r,
                    snapshot_id=snap_id,
                )
                r_snap = PitchSnapshot2D(
                    snapshot_id=snap_id,
                    timestamp=active_fixation_start.timestamp_str,
                    match_second=fix_sec,
                    event_type="slow_realignment",
                    headline=f"Replacement collectif : {elapsed:.1f} s (cible {realignment_benchmark_sec:.1f} s)",
                    tactical_note=(
                        f"{active_fixation_start.phase_context} — temps mesuré pour réorganiser le rideau "
                        f"({aligned_n} défenseurs) : {elapsed:.1f} s (référence : {realignment_benchmark_sec:.1f} s)."
                    ),
                    zone=zone_r,
                    ball_x=sf.ball_xy[0],
                    ball_y=sf.ball_xy[1],
                    ruck_x=active_fixation_start.ruck_xy[0],
                    ruck_y=active_fixation_start.ruck_xy[1],
                    median_line_x=smed,
                    severity_value=elapsed,
                    severity_unit="s",
                    players=splayers,
                    breaches=sbreaches,
                    defense_kit_hex=sf.defense_kit_hex,
                    attack_kit_hex=sf.attack_kit_hex,
                    officials_count=len(sf.officials),
                    phase_type="open_play" if sf.is_active_play else "set_piece",
                )
                realignment_phases.append((r_phase, r_snap, sf))
                active_fixation_start = p_frame if p_frame.is_fixation_point else None
                active_fixation_worst_snapshot = (
                    (p_frame, median_x, enriched_players, breaches)
                    if active_fixation_start is not None
                    else None
                )

    avg_spacing = round(float(np.mean(all_spacings)), 2) if all_spacings else 4.2
    max_gap = round(float(np.max(all_spacings)), 2) if all_spacings else 5.0

    gap_candidates_sorted = sorted(gap_candidates, key=lambda item: item[0].gap_meters, reverse=True)
    desync_sorted = sorted(desync_candidates, key=lambda item: item[0].offset_meters, reverse=True)
    realign_sorted = sorted(realignment_phases, key=lambda item: item[0].duration_sec, reverse=True)

    if realign_sorted:
        avg_realign = round(
            float(np.mean([item[0].duration_sec for item in realignment_phases])), 2
        )
        slow_count = sum(
            1 for item in realignment_phases if item[0].duration_sec > realignment_benchmark_sec
        )
    else:
        avg_realign = 3.6
        slow_count = 0

    selected_pairs: list[tuple[PitchSnapshot2D, ProjectedFrame2D]] = []
    seen_ids: set[str] = set()

    for _, snap, pf in gap_candidates_sorted[:3]:
        if snap.snapshot_id not in seen_ids:
            selected_pairs.append((snap, pf))
            seen_ids.add(snap.snapshot_id)

    for _, snap, pf in realign_sorted[:2]:
        if snap.snapshot_id not in seen_ids:
            selected_pairs.append((snap, pf))
            seen_ids.add(snap.snapshot_id)

    for _, snap, pf in desync_sorted[:2]:
        if len(selected_pairs) < 6 and snap.snapshot_id not in seen_ids:
            selected_pairs.append((snap, pf))
            seen_ids.add(snap.snapshot_id)

    # Render crisp 960x540 HD annotated real Veo thumbnails for selected snapshots before temp cleanup
    selected_snapshots: list[PitchSnapshot2D] = []
    for snap, pf in selected_pairs:
        annotated_url = _render_annotated_frame_data_url(pf, snap.players, snap.breaches)
        if annotated_url:
            snap = snap.model_copy(update={"frame_jpeg_data_url": annotated_url})
        selected_snapshots.append(snap)

    selected_snapshots.sort(key=lambda s: s.match_second)
    valid_snap_ids = {s.snapshot_id for s in selected_snapshots}

    worst_gaps = [
        ev if ev.snapshot_id in valid_snap_ids else ev.model_copy(update={"snapshot_id": ""})
        for ev, _, _ in gap_candidates_sorted[:6]
    ]
    top_desync = [
        ev if ev.snapshot_id in valid_snap_ids else ev.model_copy(update={"snapshot_id": ""})
        for ev, _, _ in desync_sorted[:5]
    ]
    slowest_phases = [
        ev if ev.snapshot_id in valid_snap_ids else ev.model_copy(update={"snapshot_id": ""})
        for ev, _, _ in realign_sorted[:5]
    ]

    gap_penalty = min(32, len(gap_candidates) * 2)
    realign_penalty = int(round(max(0.0, avg_realign - realignment_benchmark_sec) * 11.0))
    desync_penalty = min(16, int(round(len(desync_candidates) * 1.3)))
    integrity_score = max(28, min(96, 100 - gap_penalty - realign_penalty - desync_penalty))

    return DiagnosticMetricsPayload(
        match_id=match_id,
        pipeline_mode=pipeline_mode,
        device_used=device_used,
        sample_fps=sample_fps,
        sampled_frames_count=sampled_frames_count,
        effective_play_duration_sec=effective_play_duration_sec,
        dead_time_filtered_sec=dead_time_filtered_sec,
        homography_reprojection_error_m=homography_error_m,
        metrics=MatchMetricsBundle(
            defensive_line=DefensiveLineMetrics(
                avg_spacing_meters=avg_spacing,
                max_gap_meters=max_gap,
                critical_gaps_count=len(gap_candidates),
                worst_gaps=worst_gaps,
                desync_rushes_count=len(desync_candidates),
                desync_events=top_desync,
                line_integrity_score=integrity_score,
            ),
            realignment_speed=RealignmentSpeedMetrics(
                avg_realignment_sec=avg_realign,
                target_benchmark_sec=realignment_benchmark_sec,
                phases_measured_count=len(realignment_phases),
                slow_phases_count=slow_count,
                slowest_phases=slowest_phases,
            ),
        ),
        timeline_snapshots=selected_snapshots,
    )
