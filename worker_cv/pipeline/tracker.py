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


YOLO11N_RELEASE_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
)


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
    ) -> None:
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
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

        for idx, s_frame in enumerate(sampled_frames):
            frame_bgr = cv2.imread(str(s_frame.file_path))
            if frame_bgr is None:
                continue

            h_img = frame_bgr.shape[0]
            min_pitch_foot_v = 0.34 * float(h_img)  # Exclude spectators in elevated stands above far touchline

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
                    # Filter grandstand spectators above far touchline
                    if float(bbox[3]) < min_pitch_foot_v:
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
                def_cluster = 0 if (np.median(c0_u) if c0_u else 0) <= (np.median(c1_u) if c1_u else 9999) else 1

                # Sort detections from far touchline to near touchline so jersey numbers 1..15 stay spatially coherent
                ordered = sorted(
                    zip(raw_boxes, labels),
                    key=lambda item: float(item[0][1][3]),
                )

                def_list: list[tuple[int, np.ndarray, float]] = []
                att_list: list[tuple[int, np.ndarray, float]] = []

                for (tid, bbox, conf, c_vec), lbl in ordered:
                    dist_to_center = float(np.linalg.norm(c_vec - centers[lbl]))
                    # Filter neon/pink referee color outlier
                    if len(raw_boxes) >= 12 and dist_to_center > 34.0:
                        continue
                    if int(lbl) == def_cluster:
                        if len(def_list) < 15:
                            def_list.append((tid, bbox, conf))
                    else:
                        if len(att_list) < 15:
                            att_list.append((tid, bbox, conf))

                for d_idx, (tid, bbox, conf) in enumerate(def_list, start=1):
                    players.append(
                        TrackedPersonPixel(
                            track_id=tid,
                            jersey_number=d_idx,
                            role=RUGBY_ROLES_15.get(d_idx, f"Défenseur #{d_idx}"),
                            team="defense",
                            foot_u=float(0.5 * (bbox[0] + bbox[2])),
                            foot_v=float(bbox[3]),
                            confidence=round(conf, 3),
                        )
                    )

                for a_idx, (tid, bbox, conf) in enumerate(att_list, start=1):
                    players.append(
                        TrackedPersonPixel(
                            track_id=tid,
                            jersey_number=a_idx,
                            role=RUGBY_ROLES_15.get(a_idx, f"Attaquant #{a_idx}"),
                            team="attack",
                            foot_u=float(0.5 * (bbox[0] + bbox[2])),
                            foot_v=float(bbox[3]),
                            confidence=round(conf, 3),
                        )
                    )

            if players:
                def_pts = [p for p in players if p.team == "defense"]
                att_pts = [p for p in players if p.team == "attack"]
                if def_pts and att_pts:
                    # Estimate ruck/ball convergence zone between most advanced defenders & nearest attackers
                    front_def_u = float(np.percentile([p.foot_u for p in def_pts], 75))
                    front_att_u = float(np.percentile([p.foot_u for p in att_pts], 25))
                    med_u = 0.5 * (front_def_u + front_att_u)
                else:
                    med_u = float(np.median([p.foot_u for p in players]))
                med_v = float(np.median([p.foot_v for p in players]))
            else:
                med_u, med_v = 640.0, 440.0

            is_segment_jump = (s_frame.match_second - prev_sec) > 2.0
            prev_sec = s_frame.match_second
            is_fixation = is_segment_jump or (idx % 20 == 0)

            tracked_sequence.append(
                FrameTrackDetections(
                    frame_index=s_frame.frame_index,
                    match_second=s_frame.match_second,
                    timestamp_str=s_frame.timestamp_str,
                    is_fixation_point=is_fixation,
                    phase_context=f"sequence_video_reelle_{s_frame.timestamp_str.replace(':', 'm')}s",
                    ball_uv=(med_u + 8.0, med_v),
                    ruck_uv=(med_u - 8.0, med_v),
                    players=players,
                )
            )

            if progress_callback and ((idx + 1) % 25 == 0 or (idx + 1) == total_frames):
                progress_callback(idx + 1, total_frames, s_frame.timestamp_str)

        return tracked_sequence
