"""2D Rugby Pitch Homography calibration and projective transformation (OpenCV)."""

from __future__ import annotations

import cv2
import numpy as np

from shared.constants import PITCH_LENGTH_METERS, PITCH_WIDTH_METERS

# Default 6-point calibration for a standard 1280x720 panoramic camera (Veo 180° tripod at halfway line)
# Reference landmarks map camera pixel coordinates (u, v) to World Rugby pitch meters (X in [0,100], Y in [0,70]):
# - Near touchline (Y = 0m) and far touchline (Y = 70m) intersections with 22m, 50m (halfway), and 78m (opp 22m) lines.
DEFAULT_CAMERA_LANDMARKS_PX = np.array(
    [
        [150.0, 645.0],   # (X=22m, Y=0m)  Near 22m left
        [640.0, 665.0],   # (X=50m, Y=0m)  Halfway near touchline
        [1130.0, 645.0],  # (X=78m, Y=0m)  Near 22m right
        [335.0, 205.0],   # (X=22m, Y=70m) Far 22m left
        [640.0, 195.0],   # (X=50m, Y=70m) Halfway far touchline
        [945.0, 205.0],   # (X=78m, Y=70m) Far 22m right
    ],
    dtype=np.float32,
)

DEFAULT_PITCH_LANDMARKS_M = np.array(
    [
        [22.0, 0.0],
        [50.0, 0.0],
        [78.0, 0.0],
        [22.0, 70.0],
        [50.0, 70.0],
        [78.0, 70.0],
    ],
    dtype=np.float32,
)


class PitchHomography:
    """Projective transformer converting panoramic camera pixels (u, v) to 100m x 70m pitch coordinates."""

    def __init__(
        self,
        src_pixels: np.ndarray | None = None,
        dst_meters: np.ndarray | None = None,
    ) -> None:
        self.src_pixels = (
            np.asarray(src_pixels, dtype=np.float32)
            if src_pixels is not None
            else DEFAULT_CAMERA_LANDMARKS_PX.copy()
        )
        self.dst_meters = (
            np.asarray(dst_meters, dtype=np.float32)
            if dst_meters is not None
            else DEFAULT_PITCH_LANDMARKS_M.copy()
        )

        if len(self.src_pixels) < 4 or len(self.src_pixels) != len(self.dst_meters):
            raise ValueError("Homography calibration requires at least 4 matching landmark pairs.")

        matrix, _mask = cv2.findHomography(self.src_pixels, self.dst_meters, cv2.RANSAC, 2.5)
        if matrix is None:
            raise RuntimeError("cv2.findHomography failed to converge on provided pitch landmarks.")
        self.homography_matrix: np.ndarray = matrix

        inv_matrix, _ = cv2.findHomography(self.dst_meters, self.src_pixels, cv2.RANSAC, 2.5)
        if inv_matrix is None:
            inv_matrix = np.linalg.inv(self.homography_matrix)
        self.inverse_matrix: np.ndarray = inv_matrix

    def pixels_to_meters(
        self,
        points_uv: list[tuple[float, float]] | np.ndarray,
        clamp_to_pitch: bool = True,
    ) -> np.ndarray:
        """Transform N pixel foot-positions [(u, v), ...] to metric pitch positions [(X, Y), ...]."""
        arr = np.asarray(points_uv, dtype=np.float32)
        if arr.size == 0:
            return np.empty((0, 2), dtype=np.float32)

        reshaped = arr.reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(reshaped, self.homography_matrix).reshape(-1, 2)

        if clamp_to_pitch:
            projected[:, 0] = np.clip(projected[:, 0], -8.0, PITCH_LENGTH_METERS + 8.0)
            projected[:, 1] = np.clip(projected[:, 1], 0.0, PITCH_WIDTH_METERS)
        return projected

    def meters_to_pixels(
        self,
        points_xy: list[tuple[float, float]] | np.ndarray,
    ) -> np.ndarray:
        """Inverse projection from metric pitch coordinates (X, Y) to panoramic camera pixels (u, v)."""
        arr = np.asarray(points_xy, dtype=np.float32)
        if arr.size == 0:
            return np.empty((0, 2), dtype=np.float32)

        reshaped = arr.reshape(-1, 1, 2)
        pixels = cv2.perspectiveTransform(reshaped, self.inverse_matrix).reshape(-1, 2)
        return pixels

    def compute_reprojection_error_m(self) -> float:
        """Return root-mean-square reprojection error (in meters) across calibration landmarks."""
        reprojected = self.pixels_to_meters(self.src_pixels, clamp_to_pitch=False)
        diffs = np.linalg.norm(reprojected - self.dst_meters, axis=1)
        return round(float(np.sqrt(np.mean(np.square(diffs)))), 4)


def classify_pitch_zone(x_meters: float, y_meters: float) -> str:
    """Classify a metric coordinate (X, Y) into a human-readable French rugby tactical zone."""
    if x_meters < 22.0:
        longitudinal = "22m_defensifs"
    elif x_meters < 40.0:
        longitudinal = "40m_defensifs"
    elif x_meters <= 60.0:
        longitudinal = "milieu_terrain"
    elif x_meters <= 78.0:
        longitudinal = "40m_offensifs"
    else:
        longitudinal = "22m_offensifs"

    if y_meters < 15.0:
        lateral = "couloir_15m_gauche"
    elif y_meters < 28.0:
        lateral = "centre_gauche"
    elif y_meters <= 42.0:
        lateral = "axe_central"
    elif y_meters <= 55.0:
        lateral = "centre_droit"
    else:
        lateral = "couloir_15m_droit"

    return f"{longitudinal}_{lateral}"
