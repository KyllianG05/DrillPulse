"""FFmpeg 5 FPS video frame extractor and optical/histogram dead-time filter."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import ffmpeg
import numpy as np

logger = logging.getLogger("drillpulse.cv.preprocessor")


@dataclass(frozen=True)
class SampledFrame:
    """Single active play video frame retained after dead-time filtering."""

    frame_index: int
    match_second: float
    timestamp_str: str
    file_path: Path
    motion_score: float


@dataclass
class PreprocessedVideoResult:
    """Summary of FFmpeg 5 FPS sampling and dead-time removal."""

    temp_dir: Path
    sample_fps: int
    total_extracted_frames: int
    active_frames: list[SampledFrame]
    effective_play_duration_sec: int
    dead_time_filtered_sec: int


def format_match_timestamp(seconds: float) -> str:
    """Convert elapsed match seconds to MM:SS string."""
    total_sec = max(0, int(round(seconds)))
    minutes = total_sec // 60
    rem_sec = total_sec % 60
    return f"{minutes:02d}:{rem_sec:02d}"


def cleanup_temp_frames(temp_dir: Path | None) -> None:
    """Strictly delete temporary extracted frame directory (FinOps zero-leak rule)."""
    if temp_dir is not None and temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)
        logger.info("Cleaned up temporary frame directory: %s", temp_dir)


def extract_and_filter_frames(
    video_source: str,
    match_id: str,
    sample_fps: int = 5,
    width: int = 1280,
    height: int = 720,
    min_motion_threshold: float = 1.6,
) -> PreprocessedVideoResult:
    """
    Decode match video strictly at 5 FPS (1280x720) via FFmpeg and filter out
    static dead-time sequences (water breaks, conversion setups, stoppages).
    """
    temp_dir = Path(tempfile.gettempdir()) / f"frames_{match_id}"
    cleanup_temp_frames(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = str(temp_dir / "frame_%06d.jpg")
    logger.info(
        "Extracting frames at %d FPS (%dx%d) from %s into %s",
        sample_fps,
        width,
        height,
        video_source,
        temp_dir,
    )

    try:
        (
            ffmpeg.input(video_source)
            .filter("fps", fps=sample_fps)
            .filter("scale", width, height)
            .output(output_pattern, qscale=4, loglevel="error")
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as exc:
        stderr_msg = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
        cleanup_temp_frames(temp_dir)
        raise RuntimeError(f"FFmpeg extraction failed: {stderr_msg}") from exc

    frame_files = sorted(temp_dir.glob("frame_*.jpg"))
    total_frames = len(frame_files)
    if total_frames == 0:
        cleanup_temp_frames(temp_dir)
        raise RuntimeError(f"No frames extracted by FFmpeg from {video_source}")

    active_frames: list[SampledFrame] = []
    prev_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None

    for idx, frame_path in enumerate(frame_files):
        img = cv2.imread(str(frame_path))
        if img is None:
            continue

        small = cv2.resize(img, (320, 180))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        match_sec = idx / float(sample_fps)

        if prev_gray is None or prev_hist is None:
            motion_score = min_motion_threshold + 1.0
        else:
            pixel_diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
            hist_corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            hist_delta = max(0.0, 1.0 - hist_corr) * 25.0
            motion_score = pixel_diff + hist_delta

        prev_gray = gray
        prev_hist = hist

        if motion_score >= min_motion_threshold:
            active_frames.append(
                SampledFrame(
                    frame_index=idx,
                    match_second=match_sec,
                    timestamp_str=format_match_timestamp(match_sec),
                    file_path=frame_path,
                    motion_score=round(motion_score, 3),
                )
            )
        else:
            # Delete inactive dead-time frame immediately to minimize temp storage
            frame_path.unlink(missing_ok=True)

    # Guarantee at least a subset of frames if clip was very static (e.g., short synthetic test video)
    if not active_frames and frame_files:
        fallback_first = temp_dir / "frame_000001.jpg"
        if fallback_first.exists():
            active_frames.append(
                SampledFrame(
                    frame_index=0,
                    match_second=0.0,
                    timestamp_str="00:00",
                    file_path=fallback_first,
                    motion_score=0.0,
                )
            )

    effective_sec = max(1, int(round(len(active_frames) / float(sample_fps))))
    total_sec = max(effective_sec, int(round(total_frames / float(sample_fps))))
    dead_sec = max(0, total_sec - effective_sec)

    return PreprocessedVideoResult(
        temp_dir=temp_dir,
        sample_fps=sample_fps,
        total_extracted_frames=total_frames,
        active_frames=active_frames,
        effective_play_duration_sec=effective_sec,
        dead_time_filtered_sec=dead_sec,
    )


def generate_synthetic_rugby_mp4(
    output_path: Path,
    duration_sec: int = 4,
    fps: int = 10,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """
    Generate a compact synthetic panoramic rugby MP4 video via FFmpeg/OpenCV
    so local CLI tests can exercise real FFmpeg decoding without external files.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_avi = output_path.with_suffix(".avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(raw_avi), fourcc, float(fps), (width, height))

    total_frames = duration_sec * fps
    for f_idx in range(total_frames):
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:] = (34, 82, 36)  # Grass BGR

        # Draw panoramic trapezoid pitch lines
        pts = np.array([[140, 640], [1140, 640], [980, 190], [300, 190]], np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=(225, 235, 225), thickness=2)
        cv2.line(canvas, (640, 190), (640, 640), (225, 235, 225), 2)

        # Draw moving defensive line (emerald jerseys) + attacking line (sky jerseys)
        shift_x = int(18 * np.sin(f_idx * 0.25))
        for p in range(10):
            px = 230 + p * 82 + (28 if p >= 5 else 0) + shift_x
            py = 240 + p * 38
            # Torso + legs rectangle
            cv2.rectangle(canvas, (px - 8, py - 34), (px + 8, py), (75, 195, 45), -1)
            cv2.circle(canvas, (px, py - 40), 5, (190, 200, 220), -1)

            ax = px + 55
            ay = min(630, py + 12)
            cv2.rectangle(canvas, (ax - 8, ay - 34), (ax + 8, ay), (235, 175, 45), -1)
            cv2.circle(canvas, (ax, ay - 40), 5, (190, 200, 220), -1)

        writer.write(canvas)

    writer.release()

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_avi),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ],
        check=True,
    )
    raw_avi.unlink(missing_ok=True)
    return output_path
