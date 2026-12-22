"""YOLOv11 + ByteTrack Full-HD player tracking, grass-masked full-kit clustering, referee filtering & pan homography."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from sklearn.cluster import KMeans

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    YOLO = None  # type: ignore[assignment,misc]

from pipeline.homography import PitchFrameGeometry, PitchHomography, detect_pitch_geometry
from pipeline.preprocessor import SampledFrame

logger = logging.getLogger("drillpulse.cv.tracker")

RUGBY_ROLES_15: dict[int, str] = {
    1: "Pilier gauche",
    2: "Talonneur",
    3: "Pilier droit",
    4: "2e ligne gauche",
    5: "2e ligne droit",
    6: "3e ligne aile fermé",
    7: "3e ligne aile ouvert",
    8: "3e ligne centre",
    9: "Demi de mêlée",
    10: "Demi d'ouverture",
    11: "Ailier gauche",
    12: "Premier centre",
    13: "Second centre",
    14: "Ailier droit",
    15: "Arrière",
}

YOLO11_RELEASE_URLS: dict[str, str] = {
    "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    "yolo11s.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt",
}


@dataclass
class TrackedPersonPixel:
    """Single rugby player detection in camera pixel coordinates before homography projection."""

    track_id: int
    jersey_number: int
    role: str
    team: Literal["defense", "attack"]
    foot_u: float
    foot_v: float
    confidence: float
    bbox_xyxy: tuple[float, float, float, float] | None = None


@dataclass
class OfficialPersonPixel:
    """Detected match official (referee / touch judge / water carrier in high-vis vest) excluded from teams."""

    label: str
    foot_u: float
    foot_v: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass
class FrameTrackDetections:
    """Tracked players, match officials, and camera-pan homography on a single sampled frame."""

    frame_index: int
    match_second: float
    timestamp_str: str
    is_fixation_point: bool
    phase_context: str
    ball_uv: tuple[float, float]
    ruck_uv: tuple[float, float]
    players: list[TrackedPersonPixel]
    frame_path: Path | None = None
    officials: list[OfficialPersonPixel] = field(default_factory=list)
    frame_homography: PitchHomography | None = None
    near_touchline_ab: tuple[float, float] | None = None
    defense_kit_hex: str | None = None
    attack_kit_hex: str | None = None
    is_active_play: bool = True


@dataclass
class _RawCandidateBox:
    """Intermediate per-frame detection prior to global clip-wide kit clustering."""

    seg_id: int
    track_id: int
    bbox: np.ndarray
    conf: float
    foot_u: float
    foot_v: float
    kit_feat: np.ndarray
    torso_bgr: np.ndarray
    hi_vis_official_cand: bool


def detect_compute_device() -> str:
    """Automatically detect GPU (CUDA) or gracefully fallback to local CPU."""
    if torch is not None and torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        logger.info("CUDA GPU detected for YOLOv11 inference: %s", device_name)
        return "cuda:0"
    logger.info("No CUDA GPU detected — running YOLOv11 + ByteTrack in clean CPU mode.")
    return "cpu"


def _sample_kit_zone(
    frame_bgr: np.ndarray,
    bbox_xyxy: np.ndarray,
    grass_lab: np.ndarray,
    rx1: float,
    rx2: float,
    ry1: float,
    ry2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract grass-masked median (CIE-Lab, HSV, BGR) from a body sub-region (torso or shorts).
    Masks out stadium turf pixels using both HSV green bounds and CIE-Lab distance to frame grass.
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    cx1 = max(0, min(w_img - 1, x1 + int(rx1 * bw)))
    cx2 = max(cx1 + 1, min(w_img, x1 + int(rx2 * bw)))
    cy1 = max(0, min(h_img - 1, y1 + int(ry1 * bh)))
    cy2 = max(cy1 + 1, min(h_img, y1 + int(ry2 * bh)))

    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return (
            np.array([64.0, 128.0, 128.0], dtype=np.float32),
            np.array([0.0, 0.0, 64.0], dtype=np.float32),
            np.array([64.0, 64.0, 64.0], dtype=np.float32),
        )

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    bgr = crop.reshape(-1, 3).astype(np.float32)

    is_green = ((hsv[:, 0] >= 27.0) & (hsv[:, 0] <= 96.0) & (hsv[:, 1] >= 28.0)) | (
        bgr[:, 1] > np.maximum(bgr[:, 0], bgr[:, 2]) + 7.0
    )
    dist_grass = np.linalg.norm(lab - grass_lab[None, :], axis=1)
    non_grass = (~is_green) & (dist_grass > 16.0)
    if int(np.sum(non_grass)) < max(5, int(0.08 * len(lab))):
        non_grass = ~is_green

    valid_lab = lab[non_grass] if np.any(non_grass) else lab
    valid_hsv = hsv[non_grass] if np.any(non_grass) else hsv
    valid_bgr = bgr[non_grass] if np.any(non_grass) else bgr

    return (
        np.median(valid_lab, axis=0).astype(np.float32),
        np.median(valid_hsv, axis=0).astype(np.float32),
        np.median(valid_bgr, axis=0).astype(np.float32),
    )


def _extract_kit_descriptor(
    frame_bgr: np.ndarray,
    bbox_xyxy: np.ndarray,
    grass_lab: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Build a 6D chroma-weighted uniform kit descriptor [Torso Lab + Shorts Lab] and flag
    candidate high-visibility referee / touch-judge vests (neon pink/magenta or fluorescent yellow).
    """
    t_lab, t_hsv, t_bgr = _sample_kit_zone(frame_bgr, bbox_xyxy, grass_lab, 0.22, 0.78, 0.14, 0.46)
    s_lab, _, _ = _sample_kit_zone(frame_bgr, bbox_xyxy, grass_lab, 0.24, 0.76, 0.48, 0.68)

    kit_feat = np.array(
        [
            t_lab[0] * 0.08,
            t_lab[1] * 2.20,
            t_lab[2] * 1.40,
            s_lab[0] * 0.08,
            s_lab[1] * 1.90,
            s_lab[2] * 1.25,
        ],
        dtype=np.float32,
    )

    h_val, s_val, v_val = float(t_hsv[0]), float(t_hsv[1]), float(t_hsv[2])
    is_pink_ref = 138.0 <= h_val <= 174.0 and s_val >= 52.0 and v_val >= 132.0 and float(t_lab[2]) <= 131.0
    is_yellow_bib = 18.0 <= h_val <= 36.0 and s_val >= 95.0 and v_val >= 145.0 and float(t_lab[2]) >= 152.0
    return kit_feat, t_bgr, bool(is_pink_ref or is_yellow_bib)


def _bgr_to_hex(bgr: np.ndarray) -> str:
    b = int(np.clip(round(float(bgr[0])), 0, 255))
    g = int(np.clip(round(float(bgr[1])), 0, 255))
    r = int(np.clip(round(float(bgr[2])), 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def _spatial_role_label(y_meters: float, team: Literal["defense", "attack"]) -> str:
    """Assign truthful lateral pitch channel role from rectified Y meter coordinate (0..70m)."""
    prefix = "Rideau" if team == "defense" else "Ligne Att."
    if y_meters < 15.0:
        return f"{prefix} Couloir Gauche"
    if y_meters < 28.0:
        return f"{prefix} Centre-Gauche"
    if y_meters <= 42.0:
        return f"{prefix} Axe Central"
    if y_meters <= 55.0:
        return f"{prefix} Centre-Droit"
    return f"{prefix} Couloir Droit"


def _estimate_breakdown_uv(
    def_pts: list[TrackedPersonPixel],
    att_pts: list[TrackedPersonPixel],
    homography: PitchHomography,
    default_uv: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Locate the highest-density contact/ruck zone between defense and attack in metric space."""
    all_pts = def_pts + att_pts
    if len(all_pts) < 3:
        return default_uv, default_uv

    uv_arr = np.array([(p.foot_u, p.foot_v) for p in all_pts], dtype=np.float32)
    xy_arr = homography.pixels_to_meters(uv_arr)

    if def_pts and att_pts:
        n_def = len(def_pts)
        def_xy = xy_arr[:n_def]
        att_xy = xy_arr[n_def:]
        # Score each player by count of total nearby players (<5m) + proximity to opposing team
        best_score = -1e9
        best_idx = 0
        for i in range(len(all_pts)):
            dists_all = np.linalg.norm(xy_arr - xy_arr[i], axis=1)
            local_density = float(np.sum(dists_all <= 5.2))
            opp_xy = att_xy if i < n_def else def_xy
            min_opp_dist = float(np.min(np.linalg.norm(opp_xy - xy_arr[i], axis=1)))
            score = local_density * 2.5 - min_opp_dist
            if score > best_score:
                best_score = score
                best_idx = i
        center_xy = xy_arr[best_idx]
        cluster_mask = np.linalg.norm(xy_arr - center_xy, axis=1) <= 4.8
        ruck_u, ruck_v = np.median(uv_arr[cluster_mask], axis=0)
        att_side_sign = 1.0 if np.median(att_xy[:, 0]) >= np.median(def_xy[:, 0]) else -1.0
        ball_uv = (float(ruck_u + 14.0 * att_side_sign), float(ruck_v))
        return ball_uv, (float(ruck_u), float(ruck_v))

    med_u, med_v = np.median(uv_arr, axis=0)
    return (float(med_u + 8.0), float(med_v)), (float(med_u), float(med_v))


def _ensure_yolo_weights(requested_name: str) -> str:
    """Resolve local YOLOv11 weights or download via httpx (no external curl binary needed)."""
    base_name = Path(requested_name).name
    if base_name not in YOLO11_RELEASE_URLS:
        base_name = "yolo11n.pt"

    for candidate in (Path(requested_name), Path(f"/app/{base_name}"), Path(f"/tmp/Ultralytics/{base_name}")):
        if candidate.is_file() and candidate.stat().st_size > 5_000_000:
            return str(candidate)

    import httpx

    cache_path = Path(f"/tmp/Ultralytics/{base_name}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    url = YOLO11_RELEASE_URLS[base_name]
    logger.info("Downloading YOLOv11 weights (%s) via httpx to %s...", base_name, cache_path)

    content: bytes | None = None
    for verify_tls in (True, False):
        try:
            with httpx.Client(follow_redirects=True, timeout=40.0, verify=verify_tls) as client:
                resp = client.get(url)
                resp.raise_for_status()
                content = resp.content
                break
        except Exception as exc:
            if verify_tls:
                logger.warning("Standard TLS check failed on weight fetch (%s), retrying...", exc)
            else:
                raise RuntimeError(f"Impossible de télécharger les poids YOLOv11: {exc}") from exc

    if not content or len(content) < 5_000_000 or not content.startswith(b"PK\x03\x04"):
        raise RuntimeError("Fichier de poids YOLOv11 téléchargé invalide ou incomplet.")

    cache_path.write_bytes(content)
    return str(cache_path)


class RugbyPlayerTracker:
    """Full-HD YOLOv11 + ByteTrack tracker with grass/touchline filtering and global 2-team kit clustering."""

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        conf_threshold: float = 0.10,
        imgsz: int = 1536,
        defense_side: str = "auto",
    ) -> None:
        self.device = detect_compute_device()
        # Use yolo11s on GPU or when explicitly requested; yolo11n @ 1536px on CPU gives 30+ detections in 0.8s/frame
        effective_model = "yolo11s.pt" if (self.device != "cpu" and model_name == "yolo11n.pt") else model_name
        self.model_name = effective_model
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.defense_side = defense_side
        self._model: Any = None

    def _get_model(self) -> Any:
        if YOLO is None:
            raise RuntimeError("Ultralytics YOLOv11 is required for live video inference.")
        if self._model is None:
            weights_path = _ensure_yolo_weights(self.model_name)
            logger.info("Loading Ultralytics model '%s' (imgsz=%d) on device=%s...", weights_path, self.imgsz, self.device)
            self._model = YOLO(weights_path)
        return self._model

    def track_frames(
        self,
        sampled_frames: list[SampledFrame],
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> list[FrameTrackDetections]:
        """
        Two-stage tracking & global team kit separation across 5 FPS Full-HD frames:
        Stage 1: YOLOv11@1536 + ByteTrack + white-touchline off-field removal + referee/bib detection.
        Stage 2: Clip-wide 2-team kit clustering (Torso + Shorts CIE-Lab) with track_id temporal voting.
        """
        model = self._get_model()
        total_frames = len(sampled_frames)
        if total_frames == 0:
            return []

        per_frame_raw: list[
            tuple[
                SampledFrame,
                int,
                PitchFrameGeometry,
                PitchHomography,
                tuple[float, float] | None,
                list[_RawCandidateBox],
                list[OfficialPersonPixel],
            ]
        ] = []

        all_player_kit_feats: list[np.ndarray] = []
        track_kit_history: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)

        seg_id = 0
        prev_sec = -999.0
        cached_geom: PitchFrameGeometry | None = None
        ema_v_far: float | None = None
        ema_k_trans: float = 0.0
        ema_touch_ab: tuple[float, float] | None = None

        for idx, s_frame in enumerate(sampled_frames):
            frame_bgr = cv2.imread(str(s_frame.file_path))
            if frame_bgr is None:
                continue

            h_img, w_img = frame_bgr.shape[:2]
            is_segment_jump = (s_frame.match_second - prev_sec) > 1.8
            if is_segment_jump:
                seg_id += 1
                cached_geom = None
                ema_v_far = None
                ema_k_trans = 0.0
                ema_touch_ab = None
            prev_sec = s_frame.match_second

            if cached_geom is None or (idx % 3 == 0):
                cached_geom = detect_pitch_geometry(frame_bgr)
            geom = cached_geom

            results = model.track(
                source=frame_bgr,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=self.conf_threshold,
                iou=0.45,
                imgsz=self.imgsz,
                max_det=65,
                persist=not is_segment_jump,
                device=self.device,
                verbose=False,
            )

            raw_xyxy = np.empty((0, 4), dtype=np.float32)
            raw_confs = np.empty((0,), dtype=np.float32)
            raw_ids = np.empty((0,), dtype=np.int32)

            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                raw_xyxy = boxes.xyxy.cpu().numpy()
                raw_confs = boxes.conf.cpu().numpy()
                raw_ids = (
                    boxes.id.int().cpu().numpy()
                    if boxes.id is not None
                    else np.arange(1, len(raw_xyxy) + 1, dtype=np.int32)
                )

            # Confirm candidate near-touchline has >=74% of detections on the field side above it
            touch_ab = geom.near_touchline_ab
            if touch_ab is not None and len(raw_xyxy) >= 6:
                s_t, b_t = touch_ab
                above_cnt = sum(
                    1
                    for bx in raw_xyxy
                    if float(bx[3]) <= (s_t * 0.5 * float(bx[0] + bx[2]) + b_t + 12.0)
                )
                if above_cnt < 0.74 * len(raw_xyxy):
                    touch_ab = None

            # Smooth camera geometry within segment for jitter-free 2D homography
            v_far_mid = float(np.median(geom.v_far[int(0.2 * w_img) : int(0.8 * w_img)]))
            if ema_v_far is None:
                ema_v_far = v_far_mid
                ema_k_trans = geom.transverse_inv_slope
                ema_touch_ab = touch_ab
            else:
                ema_v_far = 0.72 * ema_v_far + 0.28 * v_far_mid
                ema_k_trans = 0.75 * ema_k_trans + 0.25 * geom.transverse_inv_slope
                if touch_ab is not None and ema_touch_ab is not None:
                    ema_touch_ab = (
                        0.72 * ema_touch_ab[0] + 0.28 * touch_ab[0],
                        0.72 * ema_touch_ab[1] + 0.28 * touch_ab[1],
                    )
                elif touch_ab is not None:
                    ema_touch_ab = touch_ab

            frame_homog = PitchHomography.from_frame_geometry(
                width=w_img,
                height=h_img,
                v_far_mid=ema_v_far,
                near_touchline_ab=ema_touch_ab,
                transverse_inv_slope=ema_k_trans,
                far_slope=geom.far_slope,
            )

            candidates: list[_RawCandidateBox] = []
            for tid, bbox, conf in zip(raw_ids, raw_xyxy, raw_confs):
                bw = float(bbox[2] - bbox[0])
                bh = float(bbox[3] - bbox[1])
                if bh < 13.0 or bw < 5.0 or (bw / max(1.0, bh)) > 1.38:
                    continue

                foot_u = 0.5 * float(bbox[0] + bbox[2])
                foot_v = float(bbox[3])
                ui = int(np.clip(round(foot_u), 0, w_img - 1))

                # 1. Exclude elevated stands & track behind far touchline
                if foot_v < float(geom.v_far[ui]) + 6.0:
                    continue

                # 2. Exclude coaches / medics / substitutes standing outside near white touchline
                active_touch = ema_touch_ab or touch_ab
                if active_touch is not None:
                    v_touch = active_touch[0] * foot_u + active_touch[1]
                    if foot_v > v_touch + 10.0:
                        continue

                # 3. Exclude people standing on non-grass athletics track / concrete perimeter
                p_y1 = max(0, int(foot_v) - 12)
                p_y2 = min(h_img, int(foot_v) + 12)
                p_x1 = max(0, ui - 15)
                p_x2 = min(w_img, ui + 15)
                foot_patch = geom.grass_mask[p_y1:p_y2, p_x1:p_x2]
                if foot_patch.size > 0 and float(np.mean(foot_patch > 0)) < 0.20:
                    continue

                kit_feat, torso_bgr, hi_vis_cand = _extract_kit_descriptor(
                    frame_bgr, bbox, geom.grass_lab
                )
                candidates.append(
                    _RawCandidateBox(
                        seg_id=seg_id,
                        track_id=int(tid),
                        bbox=bbox,
                        conf=float(conf),
                        foot_u=foot_u,
                        foot_v=foot_v,
                        kit_feat=kit_feat,
                        torso_bgr=torso_bgr,
                        hi_vis_official_cand=hi_vis_cand,
                    )
                )

            # Separate high-vis match officials (only when <= 3 on pitch so yellow/pink team kits stay intact!)
            hi_vis_count = sum(1 for c in candidates if c.hi_vis_official_cand)
            frame_players_raw: list[_RawCandidateBox] = []
            frame_officials: list[OfficialPersonPixel] = []

            for c in candidates:
                if c.hi_vis_official_cand and hi_vis_count <= 3 and len(candidates) >= 6:
                    frame_officials.append(
                        OfficialPersonPixel(
                            label="ARB",
                            foot_u=c.foot_u,
                            foot_v=c.foot_v,
                            bbox_xyxy=(
                                float(c.bbox[0]),
                                float(c.bbox[1]),
                                float(c.bbox[2]),
                                float(c.bbox[3]),
                            ),
                        )
                    )
                else:
                    frame_players_raw.append(c)
                    all_player_kit_feats.append(c.kit_feat)
                    track_kit_history[(c.seg_id, c.track_id)].append(c.kit_feat)

            per_frame_raw.append(
                (
                    s_frame,
                    seg_id,
                    geom,
                    frame_homog,
                    ema_touch_ab or touch_ab,
                    frame_players_raw,
                    frame_officials,
                )
            )

            if progress_callback and ((idx + 1) % 20 == 0 or (idx + 1) == total_frames):
                progress_callback(idx + 1, total_frames, s_frame.timestamp_str)

        # Stage 2: Global Clip-Wide 2-Team Kit Clustering (using per-detection samples so ID swaps
        # across a long clip never blend the two team centroids!)
        track_med_map: dict[tuple[int, int], np.ndarray] = {
            k: np.median(np.vstack(feats), axis=0) for k, feats in track_kit_history.items() if feats
        }
        if len(all_player_kit_feats) >= 4:
            feat_matrix = np.vstack(all_player_kit_feats)
            if len(feat_matrix) > 2500:
                idx_sub = np.linspace(0, len(feat_matrix) - 1, 2500, dtype=int)
                feat_fit = feat_matrix[idx_sub]
            else:
                feat_fit = feat_matrix
            kmeans = KMeans(n_clusters=2, n_init=20, random_state=42)
            kmeans.fit(feat_fit)
            kit_centers = kmeans.cluster_centers_
        else:
            kit_centers = np.array(
                [
                    [20.0, 185.0, 145.0, 20.0, 185.0, 145.0],
                    [50.0, 225.0, 155.0, 45.0, 220.0, 150.0],
                ],
                dtype=np.float32,
            )

        # Assign each (seg_id, track_id) to Kit 0 or Kit 1 via median trajectory descriptor
        track_cluster_map: dict[tuple[int, int], int] = {}
        cluster_bgr_samples: dict[int, list[np.ndarray]] = {0: [], 1: []}
        first_seg_u: dict[int, list[float]] = {0: [], 1: []}
        first_seg_id = per_frame_raw[0][1] if per_frame_raw else 1

        for (s_id, t_id), med_feat in track_med_map.items():
            d0 = float(np.linalg.norm(med_feat - kit_centers[0]))
            d1 = float(np.linalg.norm(med_feat - kit_centers[1]))
            track_cluster_map[(s_id, t_id)] = 0 if d0 <= d1 else 1

        for _, s_id, _, _, _, p_list, _ in per_frame_raw:
            for c in p_list:
                d0 = float(np.linalg.norm(c.kit_feat - kit_centers[0]))
                d1 = float(np.linalg.norm(c.kit_feat - kit_centers[1]))
                cl = 0 if d0 <= d1 else 1
                cluster_bgr_samples[cl].append(c.torso_bgr)
                if s_id == first_seg_id:
                    first_seg_u[cl].append(c.foot_u)

        kit0_bgr = (
            np.median(np.vstack(cluster_bgr_samples[0]), axis=0)
            if cluster_bgr_samples[0]
            else np.array([40.0, 40.0, 40.0])
        )
        kit1_bgr = (
            np.median(np.vstack(cluster_bgr_samples[1]), axis=0)
            if cluster_bgr_samples[1]
            else np.array([45.0, 45.0, 190.0])
        )

        logger.info(
            "Kit centers (Lab x weights): %s | tracks per cluster: %s | samples=%d",
            np.round(kit_centers / np.array([0.08, 2.20, 1.40, 0.08, 1.90, 1.25])).astype(int).tolist(),
            [sum(1 for v in track_cluster_map.values() if v == k) for k in (0, 1)],
            len(all_player_kit_feats),
        )

        # Determine which global kit cluster corresponds to the analyzed team ("defense")
        u0_med = float(np.median(first_seg_u[0])) if first_seg_u[0] else 0.0
        u1_med = float(np.median(first_seg_u[1])) if first_seg_u[1] else 9999.0
        lum0 = float(kit_centers[0, 0] + kit_centers[0, 3]) / 0.08
        lum1 = float(kit_centers[1, 0] + kit_centers[1, 3]) / 0.08
        chroma0 = float(np.hypot(kit_centers[0, 1] / 2.20 - 128.0, kit_centers[0, 2] / 1.40 - 128.0))
        chroma1 = float(np.hypot(kit_centers[1, 1] / 2.20 - 128.0, kit_centers[1, 2] / 1.40 - 128.0))

        if self.defense_side == "left":
            def_cluster = 0 if u0_med <= u1_med else 1
        elif self.defense_side == "right":
            def_cluster = 0 if u0_med >= u1_med else 1
        elif self.defense_side == "dark_kit":
            def_cluster = 0 if (lum0 - 0.35 * chroma0) <= (lum1 - 0.35 * chroma1) else 1
        elif self.defense_side == "vivid_kit":
            def_cluster = 0 if (lum0 + 0.85 * chroma0) >= (lum1 + 0.85 * chroma1) else 1
        else:
            # Auto: pick the team on the left of the opening sequence (or broader lateral spread)
            def_cluster = 0 if u0_med <= u1_med else 1

        def_kit_hex = _bgr_to_hex(kit0_bgr if def_cluster == 0 else kit1_bgr)
        att_kit_hex = _bgr_to_hex(kit1_bgr if def_cluster == 0 else kit0_bgr)

        logger.info(
            "Global 2-team kit separation complete: defense_cluster=%d (kit=%s) vs attack (kit=%s) [mode=%s]",
            def_cluster,
            def_kit_hex,
            att_kit_hex,
            self.defense_side,
        )

        # Stage 3: Build per-frame tracked players, metric motion activity, and ruck fixation points
        tracked_sequence: list[FrameTrackDetections] = []
        prev_track_xy: dict[tuple[int, int], tuple[float, float]] = {}
        # Short-horizon EMA of team score (d1 - d0) per track so a single blurred frame doesn't
        # flicker, while a ByteTrack ID swap later in the clip can NEVER poison earlier frames.
        track_score_ema: dict[tuple[int, int], tuple[float, float]] = {}
        prev_frame_sec = -999.0
        last_fixation_sec = -999.0

        for s_frame, s_id, geom, frame_homog, active_touch, p_list, officials in per_frame_raw:
            dt = s_frame.match_second - prev_frame_sec
            if dt > 1.8 or dt <= 0.0:
                prev_track_xy.clear()
                track_score_ema.clear()

            # Project candidate feet to rectified metric pitch for lateral ordering & velocity estimation
            players: list[TrackedPersonPixel] = []
            def_cands: list[tuple[_RawCandidateBox, float, float]] = []
            att_cands: list[tuple[_RawCandidateBox, float, float]] = []
            frame_speeds_mps: list[float] = []

            if p_list:
                uv_pts = [(c.foot_u, c.foot_v) for c in p_list]
                xy_pts = frame_homog.pixels_to_meters(uv_pts)
                for c, (xm, ym) in zip(p_list, xy_pts):
                    key = (c.seg_id, c.track_id)
                    if key in prev_track_xy and 0.05 <= dt <= 1.5:
                        px, py = prev_track_xy[key]
                        spd = float(np.hypot(float(xm) - px, float(ym) - py)) / dt
                        if spd <= 11.5:
                            frame_speeds_mps.append(spd)
                    prev_track_xy[key] = (float(xm), float(ym))

                    d0 = float(np.linalg.norm(c.kit_feat - kit_centers[0]))
                    d1 = float(np.linalg.norm(c.kit_feat - kit_centers[1]))
                    inst_margin = d1 - d0  # > 0 => closer to cluster 0; < 0 => closer to cluster 1
                    prev_ema = track_score_ema.get(key)
                    if prev_ema is not None and (s_frame.match_second - prev_ema[1]) <= 0.65:
                        margin = 0.45 * prev_ema[0] + 0.55 * inst_margin
                    else:
                        margin = inst_margin
                    track_score_ema[key] = (margin, s_frame.match_second)
                    cl = 0 if margin >= 0.0 else 1
                    if cl == def_cluster:
                        def_cands.append((c, float(xm), float(ym)))
                    else:
                        att_cands.append((c, float(xm), float(ym)))

            # Sort laterally from far touchline (top, small Y) to near touchline (bottom, large Y)
            def_cands.sort(key=lambda item: item[2])
            att_cands.sort(key=lambda item: item[2])

            # Keep up to 15 highest-confidence players per team on pitch (rugby union 15v15 law)
            if len(def_cands) > 15:
                top_def = set(
                    id(x[0]) for x in sorted(def_cands, key=lambda it: it[0].conf, reverse=True)[:15]
                )
                def_cands = [it for it in def_cands if id(it[0]) in top_def]
            if len(att_cands) > 15:
                top_att = set(
                    id(x[0]) for x in sorted(att_cands, key=lambda it: it[0].conf, reverse=True)[:15]
                )
                att_cands = [it for it in att_cands if id(it[0]) in top_att]

            def_nodes_px: list[TrackedPersonPixel] = []
            for d_idx, (c, _xm, ym) in enumerate(def_cands, start=1):
                node = TrackedPersonPixel(
                    track_id=c.track_id,
                    jersey_number=d_idx,
                    role=_spatial_role_label(ym, "defense"),
                    team="defense",
                    foot_u=c.foot_u,
                    foot_v=c.foot_v,
                    confidence=round(c.conf, 3),
                    bbox_xyxy=(
                        float(c.bbox[0]),
                        float(c.bbox[1]),
                        float(c.bbox[2]),
                        float(c.bbox[3]),
                    ),
                )
                def_nodes_px.append(node)
                players.append(node)

            att_nodes_px: list[TrackedPersonPixel] = []
            for a_idx, (c, _xm, ym) in enumerate(att_cands, start=1):
                node = TrackedPersonPixel(
                    track_id=c.track_id,
                    jersey_number=a_idx,
                    role=_spatial_role_label(ym, "attack"),
                    team="attack",
                    foot_u=c.foot_u,
                    foot_v=c.foot_v,
                    confidence=round(c.conf, 3),
                    bbox_xyxy=(
                        float(c.bbox[0]),
                        float(c.bbox[1]),
                        float(c.bbox[2]),
                        float(c.bbox[3]),
                    ),
                )
                att_nodes_px.append(node)
                players.append(node)

            median_speed = float(np.median(frame_speeds_mps)) if len(frame_speeds_mps) >= 3 else 1.6
            is_active_play = median_speed >= 1.05

            ball_uv, ruck_uv = _estimate_breakdown_uv(
                def_nodes_px,
                att_nodes_px,
                frame_homog,
                default_uv=(0.5 * geom.width, 0.62 * geom.height),
            )

            # Detect genuine ruck / breakdown fixation points (contact cluster + active motion transition)
            ruck_xy = frame_homog.pixels_to_meters([ruck_uv])[0]
            near_ruck_count = sum(
                1
                for _, xm, ym in (def_cands + att_cands)
                if float(np.hypot(xm - float(ruck_xy[0]), ym - float(ruck_xy[1]))) <= 4.6
            )
            is_fixation = False
            if is_active_play and near_ruck_count >= 4 and (s_frame.match_second - last_fixation_sec) >= 4.2:
                is_fixation = True
                last_fixation_sec = s_frame.match_second

            if not is_active_play:
                phase_ctx = "Phase statique (Touche / Mêlée / Arrêt)"
            elif near_ruck_count >= 5:
                phase_ctx = "Sortie de ruck — Jeu courant"
            else:
                phase_ctx = "Jeu courant — Rideau en mouvement"

            prev_frame_sec = s_frame.match_second

            tracked_sequence.append(
                FrameTrackDetections(
                    frame_index=s_frame.frame_index,
                    match_second=s_frame.match_second,
                    timestamp_str=s_frame.timestamp_str,
                    is_fixation_point=is_fixation,
                    phase_context=phase_ctx,
                    ball_uv=ball_uv,
                    ruck_uv=ruck_uv,
                    players=players,
                    frame_path=s_frame.file_path,
                    officials=officials,
                    frame_homography=frame_homog,
                    near_touchline_ab=active_touch,
                    defense_kit_hex=def_kit_hex,
                    attack_kit_hex=att_kit_hex,
                    is_active_play=is_active_play,
                )
            )

        return tracked_sequence
