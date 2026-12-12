"""FFmpeg 5 FPS video frame extractor (with HTTP Range timestamp seeking) and dead-time filter."""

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
    """Convert elapsed match seconds to MM:SS (or HH:MM:SS if >= 100 min) string."""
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
    width: int = 1920,
    height: int = 1080,
    min_motion_threshold: float = 0.65,
    segments: list[tuple[float, float]] | None = None,
) -> PreprocessedVideoResult:
    """
    Decode match video strictly at 5 FPS (1920x1080 Full HD) via FFmpeg (supporting HTTP Range
    timestamp segments like `#t=12:02`) and filter out completely frozen dead-time frames.
    """
    temp_dir = Path(tempfile.gettempdir()) / f"frames_{match_id}"
    cleanup_temp_frames(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    effective_segments = segments if segments else [(0.0, 0.0)]
    extracted_entries: list[tuple[float, Path]] = []

    try:
        for seg_idx, (start_sec, duration_sec) in enumerate(effective_segments):
            seg_pattern = str(temp_dir / f"seg{seg_idx:02d}_frame_%06d.jpg")
            input_kwargs: dict[str, float] = {}
            if start_sec > 0:
                input_kwargs["ss"] = round(start_sec, 2)
            if duration_sec > 0:
                input_kwargs["t"] = round(duration_sec, 2)

            logger.info(
                "Extracting segment #%d (start=%.1fs, duration=%s) at %d FPS (%dx%d) into %s",
                seg_idx + 1,
                start_sec,
                f"{duration_sec:.1f}s" if duration_sec > 0 else "full",
                sample_fps,
                width,
                height,
                temp_dir,
            )

            (
                ffmpeg.input(video_source, **input_kwargs)
                .filter("fps", fps=sample_fps)
                .filter("scale", width, height)
                .output(seg_pattern, qscale=2, loglevel="error")
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True)
            )

            seg_files = sorted(temp_dir.glob(f"seg{seg_idx:02d}_frame_*.jpg"))
            for local_i, fpath in enumerate(seg_files):
                true_match_sec = start_sec + (local_i / float(sample_fps))
                extracted_entries.append((true_match_sec, fpath))

    except ffmpeg.Error as exc:
        stderr_msg = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
        cleanup_temp_frames(temp_dir)
        raise RuntimeError(f"FFmpeg extraction failed: {stderr_msg}") from exc

    total_frames = len(extracted_entries)
    if total_frames == 0:
        cleanup_temp_frames(temp_dir)
        raise RuntimeError(f"Aucune image extraite par FFmpeg depuis la source vidéo.")

    active_frames: list[SampledFrame] = []
    prev_gray: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    prev_sec: float = -999.0

    for idx, (match_sec, frame_path) in enumerate(extracted_entries):
        img = cv2.imread(str(frame_path))
        if img is None:
            continue

        small = cv2.resize(img, (320, 180))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        # Reset motion baseline across discontinuous segments
        if prev_gray is None or prev_hist is None or (match_sec - prev_sec) > 2.0:
            motion_score = min_motion_threshold + 1.0
        else:
            pixel_diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
            hist_corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            hist_delta = max(0.0, 1.0 - hist_corr) * 25.0
            motion_score = pixel_diff + hist_delta

        prev_gray = gray
        prev_hist = hist
        prev_sec = match_sec

        if motion_score >= min_motion_threshold:
            active_frames.append(
                SampledFrame(
                    frame_index=idx,
                    match_second=round(match_sec, 2),
                    timestamp_str=format_match_timestamp(match_sec),
                    file_path=frame_path,
                    motion_score=round(motion_score, 3),
                )
            )
        else:
            frame_path.unlink(missing_ok=True)

    if not active_frames and extracted_entries:
        first_sec, first_path = extracted_entries[0]
        if first_path.exists():
            active_frames.append(
                SampledFrame(
                    frame_index=0,
                    match_second=round(first_sec, 2),
                    timestamp_str=format_match_timestamp(first_sec),
                    file_path=first_path,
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


def detect_play_segments(
    video_source: str,
    start_sec: float,
    duration_sec: float,
    min_segment_sec: float = 4.0,
    bridge_gap_sec: float = 6.0,
    pad_sec: float = 2.0,
) -> list[tuple[float, float]]:
    """
    Scan the WHOLE window cheaply (1 FPS, 256x144 gray) and return every effective-play interval
    as (start_sec, duration_sec). Activity = inter-frame motion (follow-cam pans + player movement);
    near-frozen stretches (stoppages, set-up, injuries) are dropped, short pauses are bridged.
    """
    w, h = 256, 144
    kwargs: dict[str, float] = {"t": round(duration_sec, 2)}
    if start_sec > 0:
        kwargs["ss"] = round(start_sec, 2)
    try:
        out, _ = (
            ffmpeg.input(video_source, **kwargs)
            .filter("fps", fps=1)
            .filter("scale", w, h)
            .output("pipe:", format="rawvideo", pix_fmt="gray", loglevel="error")
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as exc:
        stderr_msg = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else str(exc)
        raise RuntimeError(f"FFmpeg play-detection scan failed: {stderr_msg}") from exc

    frames = np.frombuffer(out, dtype=np.uint8)
    n = frames.size // (w * h)
    if n < 3:
        return [(start_sec, duration_sec)]
    frames = frames[: n * w * h].reshape(n, h, w).astype(np.float32)
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    act = np.concatenate([[diffs[0]], diffs])
    act = np.convolve(act, np.ones(3) / 3.0, mode="same")

    ref = float(np.percentile(act, 75))
    thr = max(0.9, 0.45 * ref)
    active = act >= thr
    logger.info("Play scan: %d s scanned, activity p75=%.2f thr=%.2f, active=%.0f%%", n, ref, thr, 100.0 * active.mean())

    runs: list[list[int]] = []
    for i, a in enumerate(active):
        if a:
            if runs and i - runs[-1][1] <= bridge_gap_sec:
                runs[-1][1] = i
            else:
                runs.append([i, i])
    segs: list[tuple[float, float]] = []
    for a, b in runs:
        if (b - a + 1) < min_segment_sec:
            continue
        s0 = max(0.0, a - pad_sec)
        s1 = min(float(n), b + 1 + pad_sec)
        segs.append((round(start_sec + s0, 1), round(s1 - s0, 1)))
    return segs or [(start_sec, min(duration_sec, 12.0))]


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
        canvas[:] = (34, 82, 36)

        pts = np.array([[140, 640], [1140, 640], [980, 190], [300, 190]], np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=(225, 235, 225), thickness=2)
        cv2.line(canvas, (640, 190), (640, 640), (225, 235, 225), 2)

        shift_x = int(18 * np.sin(f_idx * 0.25))
        for p in range(10):
            px = 230 + p * 82 + (28 if p >= 5 else 0) + shift_x
            py = 240 + p * 38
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
