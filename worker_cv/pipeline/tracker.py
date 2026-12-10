"""YOLOv11 + ByteTrack player detection, multi-frame ID tracking, and K-Means jersey clustering."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from sklearn.cluster import KMeans

try:
    import torch
except ImportError:  # pragma: no cover - optional on lightweight host CLI
    torch = None  # type: ignore[assignment]

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - optional on lightweight host CLI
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


class RugbyPlayerTracker:
    """YOLOv11 + ByteTrack multi-object tracker tailored for panoramic rugby footage."""

    def __init__(self, model_name: str = "yolo11n.pt", conf_threshold: float = 0.25) -> None:
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.device = detect_compute_device()
        self._model: Any = None

    def _get_model(self) -> Any:
        if YOLO is None:
            raise RuntimeError("Ultralytics YOLOv11 is required for live video inference.")
        if self._model is None:
            logger.info("Loading Ultralytics model '%s' on device=%s...", self.model_name, self.device)
            self._model = YOLO(self.model_name)
        return self._model

    def track_frames(self, sampled_frames: list[SampledFrame]) -> list[FrameTrackDetections]:
        """Run YOLOv11 + ByteTrack on person class (COCO ID 0) across sampled 5 FPS frames."""
        model = self._get_model()
        tracked_sequence: list[FrameTrackDetections] = []

        for idx, s_frame in enumerate(sampled_frames):
            frame_bgr = cv2.imread(str(s_frame.file_path))
            if frame_bgr is None:
                continue

            results = model.track(
                source=frame_bgr,
                tracker="bytetrack.yaml",
                classes=[0],  # COCO class 0 = person
                conf=self.conf_threshold,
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
                    color_vec = _extract_torso_lab_color(frame_bgr, bbox)
                    raw_boxes.append((int(tid), bbox, float(conf), color_vec))

            players: list[TrackedPersonPixel] = []
            if len(raw_boxes) >= 2:
                color_matrix = np.vstack([item[3] for item in raw_boxes])
                kmeans = KMeans(n_clusters=2, n_init=5, random_state=42)
                labels = kmeans.fit_predict(color_matrix)
                centers = kmeans.cluster_centers_

                # Assign cluster with smaller median X (closer to own try-line on left) as defense
                c0_u = [0.5 * (raw_boxes[i][1][0] + raw_boxes[i][1][2]) for i in range(len(raw_boxes)) if labels[i] == 0]
                c1_u = [0.5 * (raw_boxes[i][1][0] + raw_boxes[i][1][2]) for i in range(len(raw_boxes)) if labels[i] == 1]
                def_cluster = 0 if (np.median(c0_u) if c0_u else 0) <= (np.median(c1_u) if c1_u else 9999) else 1

                def_num = 1
                att_num = 1
                for (tid, bbox, conf, c_vec), lbl in zip(raw_boxes, labels):
                    # Filter isolated referee if far from both jersey cluster centroids
                    dist_to_center = float(np.linalg.norm(c_vec - centers[lbl]))
                    if len(raw_boxes) > 16 and dist_to_center > 42.0:
                        continue

                    is_def = int(lbl) == def_cluster
                    team: Literal["defense", "attack"] = "defense" if is_def else "attack"
                    if is_def:
                        j_num = ((def_num - 1) % 15) + 1
                        def_num += 1
                    else:
                        j_num = ((att_num - 1) % 15) + 1
                        att_num += 1

                    foot_u = float(0.5 * (bbox[0] + bbox[2]))
                    foot_v = float(bbox[3])
                    players.append(
                        TrackedPersonPixel(
                            track_id=tid,
                            jersey_number=j_num,
                            role=RUGBY_ROLES_15.get(j_num, f"Joueur #{j_num}"),
                            team=team,
                            foot_u=foot_u,
                            foot_v=foot_v,
                            confidence=round(conf, 3),
                        )
                    )

            # Estimate ball/ruck center from median convergence point of front lines
            if players:
                med_u = float(np.median([p.foot_u for p in players]))
                med_v = float(np.median([p.foot_v for p in players]))
            else:
                med_u, med_v = 640.0, 420.0

            is_fixation = (idx % 25 == 0)
            tracked_sequence.append(
                FrameTrackDetections(
                    frame_index=s_frame.frame_index,
                    match_second=s_frame.match_second,
                    timestamp_str=s_frame.timestamp_str,
                    is_fixation_point=is_fixation,
                    phase_context="phase_jeu_continu_5fps",
                    ball_uv=(med_u, med_v),
                    ruck_uv=(med_u - 12.0, med_v),
                    players=players,
                )
            )

        return tracked_sequence
