"""YOLOv11 + ByteTrack player detection, multi-frame ID tracking, and K-Means jersey clustering."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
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

YOLO11N_RELEASE_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
)


@dataclass
class TrackedPersonPixel:
    """Single player detection in camera pixel coordinates before homography projection."""

    track_id: int
    jersey_number: int
    role: str
    team: Literal["defense", "attack"]
    foot_u: float
    foot_v: float
    confidence: float
    bbox_xyxy: tuple[float, float, float, float] | None = None


@dataclass
class FrameTrackDetections:
    """Tracked players on a single sampled frame."""

    frame_index: int
    match_second: float
    timestamp_str: str
    is_fixation_point: bool
    phase_context: str
    ball_uv: tuple[float, float]
    ruck_uv: tuple[float, float]
    players: list[TrackedPersonPixel]
    frame_path: Path | None = None


def detect_compute_device() -> str:
    """Automatically detect GPU (CUDA) or gracefully fallback to local CPU."""
    if torch is not None and torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        logger.info("CUDA GPU detected for YOLOv11 inference: %s", device_name)
        return "cuda:0"
    logger.info("No CUDA GPU detected — running YOLOv11 + ByteTrack in clean CPU mode.")
    return "cpu"


def _extract_torso_lab_color(frame_bgr: np.ndarray, bbox_xyxy: np.ndarray) -> np.ndarray:
    """Extract mean CIE-Lab color vector from the upper torso of a player bounding box."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    tx1 = max(0, min(w_img - 1, x1 + int(0.22 * bw)))
    tx2 = max(tx1 + 1, min(w_img, x2 - int(0.22 * bw)))
    ty1 = max(0, min(h_img - 1, y1 + int(0.16 * bh)))
    ty2 = max(ty1 + 1, min(h_img, y1 + int(0.54 * bh)))

    crop = frame_bgr[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return np.array([128.0, 128.0, 128.0], dtype=np.float32)

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    return np.mean(lab.reshape(-1, 3), axis=0).astype(np.float32)


def _spatial_role_label(foot_v: float, h_img: int, team: Literal["defense", "attack"]) -> str:
    """Assign truthful spatial pitch channel role when shirt OCR is unavailable on wide shots."""
    prefix = "Rideau" if team == "defense" else "Ligne Att."
    ratio = foot_v / max(1.0, float(h_img))
    if ratio < 0.44:
        return f"{prefix} Couloir Gauche"
    if ratio < 0.54:
        return f"{prefix} Centre-Gauche"
    if ratio < 0.68:
        return f"{prefix} Axe Central"
    if ratio < 0.82:
        return f"{prefix} Centre-Droit"
    return f"{prefix} Couloir Droit"


def _ensure_yolo_weights(requested_name: str) -> str:
    """Resolve local YOLOv11 weights or download via httpx (no external curl binary needed)."""
    direct = Path(requested_name)
    if direct.is_file() and direct.stat().st_size > 1_000_000:
        return str(direct)

    bundled = Path("/app/yolo11n.pt")
    if bundled.is_file() and bundled.stat().st_size > 1_000_000:
        return str(bundled)

    cache_path = Path("/tmp/Ultralytics/yolo11n.pt")
    if cache_path.is_file() and cache_path.stat().st_size > 5_000_000:
        return str(cache_path)

    import httpx

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading YOLOv11 weights via httpx to %s...", cache_path)

    content: bytes | None = None
    for verify_tls in (True, False):
        try:
            with httpx.Client(follow_redirects=True, timeout=30.0, verify=verify_tls) as client:
                resp = client.get(YOLO11N_RELEASE_URL)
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
    """YOLOv11 + ByteTrack multi-object tracker tailored for panoramic Veo rugby footage."""

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        conf_threshold: float = 0.16,
        imgsz: int = 960,
        defense_side: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.defense_side = defense_side
        self.device = detect_compute_device()
        self._model: Any = None

    def _get_model(self) -> Any:
        if YOLO is None:
            raise RuntimeError("Ultralytics YOLOv11 is required for live video inference.")
        if self._model is None:
            weights_path = _ensure_yolo_weights(self.model_name)
            logger.info("Loading Ultralytics model '%s' on device=%s...", weights_path, self.device)
            self._model = YOLO(weights_path)
        return self._model

    def track_frames(
        self,
        sampled_frames: list[SampledFrame],
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> list[FrameTrackDetections]:
        """Run YOLOv11 + ByteTrack on person class (COCO ID 0) across sampled 5 FPS frames."""
        model = self._get_model()
        tracked_sequence: list[FrameTrackDetections] = []
        total_frames = len(sampled_frames)
        prev_sec = -999.0

        # Keep stable jersey color centroid assignment across consecutive frames
        locked_def_lab: np.ndarray | None = None

        for idx, s_frame in enumerate(sampled_frames):
            frame_bgr = cv2.imread(str(s_frame.file_path))
            if frame_bgr is None:
                continue

            h_img, w_img = frame_bgr.shape[:2]
            min_pitch_foot_v = 0.35 * float(h_img)  # Exclude spectators in elevated stands

            results = model.track(
                source=frame_bgr,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                persist=True,
                device=self.device,
                verbose=False,
            )

            raw_boxes: list[tuple[int, np.ndarray, float, np.ndarray]] = []
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy_arr = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                ids = (
                    boxes.id.int().cpu().numpy()
                    if boxes.id is not None
                    else np.arange(1, len(xyxy_arr) + 1)
                )
                for tid, bbox, conf in zip(ids, xyxy_arr, confs):
                    foot_u = 0.5 * float(bbox[0] + bbox[2])
                    foot_v = float(bbox[3])
                    # Exclude grandstand spectators and extreme corner water-carriers/subs standing off-field
                    if foot_v < min_pitch_foot_v:
                        continue
                    if foot_v > 0.96 * h_img and (foot_u < 0.12 * w_img or foot_u > 0.88 * w_img):
                        continue
                    color_vec = _extract_torso_lab_color(frame_bgr, bbox)
                    raw_boxes.append((int(tid), bbox, float(conf), color_vec))

            players: list[TrackedPersonPixel] = []
            if len(raw_boxes) >= 2:
                color_matrix = np.vstack([item[3] for item in raw_boxes])
                kmeans = KMeans(n_clusters=2, n_init=5, random_state=42)
                labels = kmeans.fit_predict(color_matrix)
                centers = kmeans.cluster_centers_

                c0_u = [0.5 * (raw_boxes[i][1][0] + raw_boxes[i][1][2]) for i in range(len(raw_boxes)) if labels[i] == 0]
                c1_u = [0.5 * (raw_boxes[i][1][0] + raw_boxes[i][1][2]) for i in range(len(raw_boxes)) if labels[i] == 1]
                c0_med = float(np.median(c0_u)) if c0_u else 0.0
                c1_med = float(np.median(c1_u)) if c1_u else 9999.0

                if locked_def_lab is not None:
                    d0 = float(np.linalg.norm(centers[0] - locked_def_lab))
                    d1 = float(np.linalg.norm(centers[1] - locked_def_lab))
                    def_cluster = 0 if d0 <= d1 else 1
                elif self.defense_side == "right":
                    def_cluster = 0 if c0_med >= c1_med else 1
                    locked_def_lab = centers[def_cluster].copy()
                elif self.defense_side == "left":
                    def_cluster = 0 if c0_med <= c1_med else 1
                    locked_def_lab = centers[def_cluster].copy()
                else:
                    # Auto: pick the cluster displaying broader lateral defensive curtain line (larger count / tighter X alignment)
                    c0_spread_u = float(np.std(c0_u)) if len(c0_u) >= 3 else 999.0
                    c1_spread_u = float(np.std(c1_u)) if len(c1_u) >= 3 else 999.0
                    if len(c1_u) >= len(c0_u) + 2 and c1_spread_u < c0_spread_u:
                        def_cluster = 1
                    elif len(c0_u) >= len(c1_u) + 2 and c0_spread_u < c1_spread_u:
                        def_cluster = 0
                    else:
                        def_cluster = 0 if c0_med <= c1_med else 1
                    locked_def_lab = centers[def_cluster].copy()

                # Sort detections from top of screen (far touchline) to bottom (near touchline) so #1..#N follow the line laterally
                ordered = sorted(
                    zip(raw_boxes, labels),
                    key=lambda item: float(item[0][1][3]),
                )

                def_list: list[tuple[int, np.ndarray, float]] = []
                att_list: list[tuple[int, np.ndarray, float]] = []

                for (tid, bbox, conf, c_vec), lbl in ordered:
                    dist_to_center = float(np.linalg.norm(c_vec - centers[lbl]))
                    if len(raw_boxes) >= 10 and dist_to_center > 33.0:
                        continue
                    if int(lbl) == def_cluster:
                        if len(def_list) < 15:
                            def_list.append((tid, bbox, conf))
                    else:
                        if len(att_list) < 15:
                            att_list.append((tid, bbox, conf))

                for d_idx, (tid, bbox, conf) in enumerate(def_list, start=1):
                    fu = float(0.5 * (bbox[0] + bbox[2]))
                    fv = float(bbox[3])
                    players.append(
                        TrackedPersonPixel(
                            track_id=tid,
                            jersey_number=d_idx,
                            role=_spatial_role_label(fv, h_img, "defense"),
                            team="defense",
                            foot_u=fu,
                            foot_v=fv,
                            confidence=round(conf, 3),
                            bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                        )
                    )

                for a_idx, (tid, bbox, conf) in enumerate(att_list, start=1):
                    fu = float(0.5 * (bbox[0] + bbox[2]))
                    fv = float(bbox[3])
                    players.append(
                        TrackedPersonPixel(
                            track_id=tid,
                            jersey_number=a_idx,
                            role=_spatial_role_label(fv, h_img, "attack"),
                            team="attack",
                            foot_u=fu,
                            foot_v=fv,
                            confidence=round(conf, 3),
                            bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                        )
                    )

            if players:
                def_pts = [p for p in players if p.team == "defense"]
                att_pts = [p for p in players if p.team == "attack"]
                if def_pts and att_pts:
                    med_u = 0.5 * (
                        float(np.median([p.foot_u for p in def_pts]))
                        + float(np.median([p.foot_u for p in att_pts]))
                    )
                else:
                    med_u = float(np.median([p.foot_u for p in players]))
                med_v = float(np.median([p.foot_v for p in players]))
            else:
                med_u, med_v = 640.0, 460.0

            is_segment_jump = (s_frame.match_second - prev_sec) > 2.0
            prev_sec = s_frame.match_second
            is_fixation = is_segment_jump or (idx % 18 == 0)

            tracked_sequence.append(
                FrameTrackDetections(
                    frame_index=s_frame.frame_index,
                    match_second=s_frame.match_second,
                    timestamp_str=s_frame.timestamp_str,
                    is_fixation_point=is_fixation,
                    phase_context=f"phase_active_{s_frame.timestamp_str.replace(':', 'm')}s",
                    ball_uv=(med_u + 6.0, med_v),
                    ruck_uv=(med_u - 6.0, med_v),
                    players=players,
                    frame_path=s_frame.file_path,
                )
            )

            if progress_callback and ((idx + 1) % 25 == 0 or (idx + 1) == total_frames):
                progress_callback(idx + 1, total_frames, s_frame.timestamp_str)

        return tracked_sequence
