"""2D Rugby Pitch Homography calibration, grass/white-line geometry detection, and OpenCV projection."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from shared.constants import PITCH_LENGTH_METERS, PITCH_WIDTH_METERS

# Default 6-point calibration (used by synthetic panoramic simulator & fallback)
DEFAULT_CAMERA_LANDMARKS_PX = np.array(
    [
        [300.0, 274.0],   # Far touchline left   -> (X=34m, Y=5m)
        [680.0, 272.0],   # Far touchline center -> (X=48m, Y=5m)
        [1020.0, 276.0],  # Far touchline right  -> (X=62m, Y=5m)
        [60.0, 708.0],    # Near touchline left  -> (X=30m, Y=65m)
        [600.0, 712.0],   # Near touchline mid   -> (X=50m, Y=65m)
        [1220.0, 708.0],  # Near touchline right -> (X=70m, Y=65m)
    ],
    dtype=np.float32,
)

DEFAULT_PITCH_LANDMARKS_M = np.array(
    [
        [34.0, 5.0],
        [48.0, 5.0],
        [62.0, 5.0],
        [30.0, 65.0],
        [50.0, 65.0],
        [70.0, 65.0],
    ],
    dtype=np.float32,
)


@dataclass
class PitchFrameGeometry:
    """Detected playable grass field, white touchlines, and camera pan shear on a real video frame."""

    width: int
    height: int
    v_far: np.ndarray
    near_touchline_ab: tuple[float, float] | None
    transverse_inv_slope: float
    grass_lab: np.ndarray
    grass_mask: np.ndarray
    far_slope: float = 0.0


def detect_pitch_geometry(frame_bgr: np.ndarray) -> PitchFrameGeometry:
    """
    Segment the rugby grass field and detect real white touchlines & transverse pitch lines
    (22m / 10m / 50m / try-lines) to filter off-field staff and rectify follow-cam pan angle.
    """
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    grass = (
        (hsv[:, :, 0] >= 27)
        & (hsv[:, :, 0] <= 96)
        & (hsv[:, :, 1] >= 28)
        & (hsv[:, :, 2] >= 34)
    ).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    grass_clean = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, kernel)
    grass_clean = cv2.morphologyEx(grass_clean, cv2.MORPH_OPEN, kernel)

    lab_img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    grass_pixels = lab_img[grass_clean > 0]
    if len(grass_pixels) > 400:
        sample_idx = np.random.RandomState(42).choice(
            len(grass_pixels),
            min(5000, len(grass_pixels)),
            replace=False,
        )
        grass_lab = np.median(grass_pixels[sample_idx], axis=0).astype(np.float32)
    else:
        grass_lab = np.array([115.0, 115.0, 145.0], dtype=np.float32)

    # 1. Far touchline curve v_far(u): top edge of sustained green turf per column
    v_far = np.full(w, int(0.28 * h), dtype=np.int32)
    xs: list[int] = []
    ys: list[int] = []
    min_run = max(30, int(0.04 * h))
    for u in range(0, w, 16):
        nz = np.where(grass_clean[:, u] > 0)[0]
        if len(nz) > min_run:
            xs.append(u)
            ys.append(int(nz[0]))
    if len(xs) >= 4:
        v_far = np.interp(np.arange(w), xs, ys).astype(np.int32)

    # 2. Morphological white-line extraction inside playable grass
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    tophat_k = max(15, int(round(0.012 * w)) | 1)
    tophat = cv2.morphologyEx(
        gray,
        cv2.MORPH_TOPHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (tophat_k, tophat_k)),
    )
    eroded_grass = cv2.erode(
        grass_clean,
        cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)),
    )
    white_lines = (
        (tophat > 21)
        & (gray > 136)
        & (hsv[:, :, 1] < 82)
        & (eroded_grass > 0)
    ).astype(np.uint8) * 255

    # Mask image borders so frame edges never trigger Hough segments
    border = 12
    white_lines[h - border :, :] = 0
    white_lines[:border, :] = 0
    white_lines[:, :border] = 0
    white_lines[:, w - border :] = 0
    white_dil = cv2.dilate(
        white_lines,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )

    min_len = max(90, int(0.075 * w))
    lines = cv2.HoughLinesP(
        white_lines,
        1,
        np.pi / 180.0,
        threshold=60,
        minLineLength=min_len,
        maxLineGap=30,
    )

    near_touchline_ab: tuple[float, float] | None = None
    transverse_candidates: list[tuple[float, float]] = []

    if lines is not None:
        cand_touch: list[tuple[float, float, float, float, float]] = []
        for seg in lines.reshape(-1, 4):
            x1, y1, x2, y2 = map(float, seg)
            dx = x2 - x1
            dy = y2 - y1
            length = float(np.hypot(dx, dy))
            if abs(dx) < 20.0:
                if abs(dy) >= 0.06 * h:
                    transverse_candidates.append((dx / (dy if abs(dy) > 1e-3 else 1.0), length))
                continue

            slope = dy / dx
            mid_y = 0.5 * (y1 + y2)
            # Candidate near-touchline: shallow slope in lower half of image
            if abs(slope) <= 0.36 and 0.48 * h <= mid_y <= 0.95 * h and length >= min_len:
                intercept = y1 - slope * x1
                cand_touch.append((slope, intercept, length, min(x1, x2), max(x1, x2)))
            elif abs(slope) >= 0.38 and abs(dy) >= 0.06 * h:
                inv_s = dx / dy
                if abs(inv_s) <= 2.3:
                    transverse_candidates.append((inv_s, length))

        # Validate continuous white-pixel occupancy along candidate near-touchlines (rejects 5m/15m X-marks)
        best_score = 0.0
        for s0, b0, _, _, _ in cand_touch:
            mid_v0 = s0 * (0.5 * w) + b0
            inliers = [
                c
                for c in cand_touch
                if abs(c[0] - s0) < 0.042 and abs((c[0] * 0.5 * w + c[1]) - mid_v0) < 22.0
            ]
            tot_len = sum(c[2] for c in inliers)
            min_u = int(max(0, min(c[3] for c in inliers)))
            max_u = int(min(w - 1, max(c[4] for c in inliers)))
            span_u = max_u - min_u
            if span_u < int(0.42 * w):
                continue

            s_avg = sum(c[0] * c[2] for c in inliers) / max(1.0, tot_len)
            b_avg = sum(c[1] * c[2] for c in inliers) / max(1.0, tot_len)
            us = np.arange(min_u, max_u, 4)
            if len(us) < 15:
                continue
            vs = np.clip(np.round(s_avg * us + b_avg).astype(int), 0, h - 1)
            occupancy = float(np.mean(white_dil[vs, us] > 0))
            score = span_u * occupancy
            if occupancy >= 0.42 and score > best_score:
                best_score = score
                near_touchline_ab = (float(s_avg), float(b_avg))

    # Estimate transverse white-line inverse slope (du / dv along constant longitudinal X lines)
    trans_inv_slope = 0.0
    if transverse_candidates:
        # Filter sign-consistent transverse lines when near touchline indicates pan direction
        filtered_t = transverse_candidates
        if near_touchline_ab is not None and abs(near_touchline_ab[0]) > 0.03:
            expected_sign = -1.0 if near_touchline_ab[0] > 0 else 1.0
            aligned_t = [t for t in transverse_candidates if t[0] * expected_sign >= -0.15]
            if aligned_t:
                filtered_t = aligned_t
        vals = np.array([t[0] for t in filtered_t], dtype=np.float32)
        weights = np.array([t[1] for t in filtered_t], dtype=np.float32)
        order = np.argsort(vals)
        cum_w = np.cumsum(weights[order])
        med_idx = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
        trans_inv_slope = float(vals[order[min(med_idx, len(vals) - 1)]])
    elif near_touchline_ab is not None:
        trans_inv_slope = float(np.clip(-10.2 * near_touchline_ab[0], -1.45, 1.45))

    trans_inv_slope = float(np.clip(trans_inv_slope, -1.55, 1.55))

    far_slope = 0.0
    lo, hi = int(0.12 * w), int(0.88 * w)
    if hi - lo > 50:
        xs_f = np.arange(lo, hi, 8)
        ys_f = v_far[xs_f].astype(np.float64)
        sl, ic = np.polyfit(xs_f, ys_f, 1)
        for _ in range(2):  # robust refit, drop trees / stands outliers
            res = np.abs(ys_f - (sl * xs_f + ic))
            keep = res <= max(6.0, 1.5 * float(np.median(res)))
            if keep.sum() >= 6:
                sl, ic = np.polyfit(xs_f[keep], ys_f[keep], 1)
        far_slope = float(np.clip(sl, -0.2, 0.2))

    return PitchFrameGeometry(
        far_slope=far_slope,
        width=w,
        height=h,
        v_far=v_far,
        near_touchline_ab=near_touchline_ab,
        transverse_inv_slope=trans_inv_slope,
        grass_lab=grass_lab,
        grass_mask=grass_clean,
    )


class PitchHomography:
    """Projective transformer converting Veo camera pixels (u, v) to 100m x 70m pitch coordinates."""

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

    @classmethod
    def from_frame_geometry(
        cls,
        width: int,
        height: int,
        v_far_mid: float,
        near_touchline_ab: tuple[float, float] | None,
        transverse_inv_slope: float,
        far_slope: float = 0.0,
    ) -> "PitchHomography":
        """
        Build a camera-pan-rectified homography from detected stadium grass & white pitch lines:
        - Points along transverse white lines (du/dv = transverse_inv_slope) map to constant X meters
        - Far touchline v_far maps to Y = 3.5m; near white touchline maps to Y = 66.5m
        """
        w = float(width)
        h = float(height)
        v_top = float(np.clip(v_far_mid, 0.16 * h, 0.46 * h))

        if near_touchline_ab is not None:
            s_near, b_near = near_touchline_ab
            v_bot_mid = float(np.clip(s_near * (0.5 * w) + b_near, v_top + 0.24 * h, 1.15 * h))
            y_bot_m = 66.5
        else:
            s_near = 0.0
            v_bot_mid = float(max(v_top + 0.45 * h, 1.04 * h))
            y_bot_m = 61.5
        s_far = float(np.clip(far_slope, -0.2, 0.2))

        # Pinhole camera on the touchline (side, ~mid pitch): image row v = v_h + A / D, where D is the
        # distance from the camera along the pitch width. Solve horizon v_h from the two known touchlines.
        # On a Veo mast overlooking a 70m pitch, player height ratio near/far is ~2.7-3.0 -> d_cam ~32m.
        d_cam = 32.0  # effective optical setback: camera -> near touchline (m)
        cam_h = 7.0   # camera height above turf (m)
        d_near = d_cam + (66.5 - y_bot_m)
        d_far = d_cam + (66.5 - 3.5)
        denom = (1.0 / d_near) - (1.0 / d_far)
        a_coef = (v_bot_mid - v_top) / max(denom, 1e-6)
        v_h = v_top - a_coef / d_far

        # Depth (width-of-pitch) lines are NOT parallel in the image: they fan out from a vanishing point
        # on the horizon. Defensive lines (perpendicular to the touchline) are lines through that VP.
        k_trans = float(np.clip(transverse_inv_slope, -1.45, 1.45))
        u_c = 0.5 * w
        u_vp = u_c + k_trans * (v_h - v_bot_mid)
        u_vp = float(np.clip(u_vp, -2.5 * w, 3.5 * w))

        def near_pt(u: float) -> tuple[float, float]:
            return u, v_bot_mid + s_near * (u - u_c)

        def far_hit(pu: float, pv: float) -> tuple[float, float]:
            # intersect line P->VP with far line v = v_top + s_far * (u - u_c)
            du = u_vp - pu
            dv = v_h - pv
            if abs(dv) < 1e-6:
                return pu, v_top
            # param t: v = pv + t*dv ; u = pu + t*du
            # pv + t*dv = v_top + s_far*(pu + t*du - u_c)
            t = (v_top + s_far * (pu - u_c) - pv) / (dv - s_far * du)
            return pu + t * du, pv + t * dv

        u_left_n, u_right_n = 0.04 * w, 0.96 * w
        nl = near_pt(u_left_n)
        nr = near_pt(u_right_n)
        fl = far_hit(*nl)
        fr = far_hit(*nr)

        px_per_m_near = max(10.0, (v_bot_mid - v_h) / cam_h)
        half_span_x = float(np.clip(0.46 * w / px_per_m_near, 14.0, 44.0))
        x_center = float(np.clip(50.0 + 13.5 * k_trans, 26.0, 74.0))

        src_px = np.array([fl, fr, nl, nr], dtype=np.float32)
        dst_m = np.array(
            [
                [x_center - half_span_x, 3.5],
                [x_center + half_span_x, 3.5],
                [x_center - half_span_x, y_bot_m],
                [x_center + half_span_x, y_bot_m],
            ],
            dtype=np.float32,
        )
        return cls(src_pixels=src_px, dst_meters=dst_m)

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
            projected[:, 0] = np.clip(projected[:, 0], 2.0, PITCH_LENGTH_METERS - 2.0)
            projected[:, 1] = np.clip(projected[:, 1], 2.0, PITCH_WIDTH_METERS - 2.0)
        return projected

    def meters_to_pixels(
        self,
        points_xy: list[tuple[float, float]] | np.ndarray,
    ) -> np.ndarray:
        """Inverse projection from metric pitch coordinates (X, Y) to camera pixels (u, v)."""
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
