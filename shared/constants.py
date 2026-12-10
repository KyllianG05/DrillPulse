"""Shared domain constants for DrillPulse rugby tactical analysis."""

from enum import Enum

# Normalized World Rugby pitch dimensions (in-play area, try-line to try-line)
PITCH_LENGTH_METERS: float = 100.0
PITCH_WIDTH_METERS: float = 70.0
INGOAL_DEPTH_METERS: float = 10.0

# Pipeline & Tactical Thresholds (FinOps 5 FPS batch spec)
DEFAULT_SAMPLE_FPS: int = 5
DEFAULT_GAP_THRESHOLD_M: float = 5.0
DEFAULT_DESYNC_THRESHOLD_M: float = 1.5
DEFAULT_REALIGNMENT_BENCHMARK_SEC: float = 3.5
DEFAULT_MIN_ALIGNED_DEFENDERS: int = 8

# Celery Task Name shared between FastAPI producer & Worker CV consumer
CELERY_ANALYZE_MATCH_TASK: str = "worker_cv.analyze_match"


class MatchStatus(str, Enum):
    """Lifecycle states of a rugby match tactical analysis."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
