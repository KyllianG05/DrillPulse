"""Native Veo match URL resolver (app.veo.co/matches/<slug>/#t=MM:SS -> CDN MP4 + timestamp)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import httpx

logger = logging.getLogger("drillpulse.cv.veo_resolver")

VEO_MATCH_REGEX = re.compile(r"https?://(?:app\.)?veo\.co/matches/(?P<slug>[0-9A-Za-z_-]+)")
TIMESTAMP_TOKEN_REGEX = re.compile(
    r"(?:^|[#?&])t=(?P<val>[0-9]+(?::[0-9]{1,2}){1,2}|[0-9]+(?:m[0-9]+s?)?|[0-9]+)",
    re.IGNORECASE,
)

VEO_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


@dataclass(frozen=True)
class ResolvedVideoSource:
    """Resolved direct MP4 stream URL, metadata, and extraction time windows."""

    original_url: str
    stream_url: str
    is_veo: bool
    veo_slug: str | None
    match_title: str | None
    total_duration_sec: float | None
    start_timestamp_sec: float | None
    # List of (start_sec, duration_sec) segments to decode via FFmpeg HTTP Range seek
    segments: list[tuple[float, float]]


def parse_timestamp_value(raw: str) -> float | None:
    """Parse '12:02', '01:12:02', '12m02s', or '722' into seconds."""
    val = raw.strip().lower()
    if not val:
        return None

    if ":" in val:
        parts = [int(p) for p in val.split(":")]
        if len(parts) == 2:
            return float(parts[0] * 60 + parts[1])
        if len(parts) == 3:
            return float(parts[0] * 3600 + parts[1] * 60 + parts[2])

    m_match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?", val)
    if m_match and any(m_match.groups()):
        h = int(m_match.group(1) or 0)
        m = int(m_match.group(2) or 0)
        s = int(m_match.group(3) or 0)
        if h or m or s:
            return float(h * 3600 + m * 60 + s)

    if val.isdigit():
        return float(int(val))

    return None


def extract_timestamp_from_url(url: str) -> float | None:
    """Extract optional `#t=12:02` or `?t=722` timestamp offset from a match URL."""
    match = TIMESTAMP_TOKEN_REGEX.search(url)
    if match:
        return parse_timestamp_value(match.group("val"))

    parsed = urlparse(url)
    if parsed.fragment:
        if parsed.fragment.startswith("t="):
            return parse_timestamp_value(parsed.fragment[2:])
    qs = parse_qs(parsed.query)
    if "t" in qs and qs["t"]:
        return parse_timestamp_value(qs["t"][0])
    return None


def resolve_video_source(
    video_url: str,
    *,
    clip_window_sec: float = 30.0,
    on_cpu: bool = True,
) -> ResolvedVideoSource:
    """
    Resolve a Veo sharing URL (`https://app.veo.co/matches/<slug>/#t=12:02`) or direct MP4 URL
    into a streamable MP4 URL + optimal analysis time windows.
    """
    clean_url = video_url.strip()
    start_ts = extract_timestamp_from_url(clean_url)
    veo_match = VEO_MATCH_REGEX.search(clean_url)

    if not veo_match:
        # Standard direct .mp4 URL or local path (strip #t=... fragment for FFmpeg)
        base_stream = clean_url.split("#", 1)[0]
        segments = [(start_ts, clip_window_sec)] if start_ts is not None else [(0.0, clip_window_sec if on_cpu else 0.0)]
        return ResolvedVideoSource(
            original_url=clean_url,
            stream_url=base_stream,
            is_veo=False,
            veo_slug=None,
            match_title=None,
            total_duration_sec=None,
            start_timestamp_sec=start_ts,
            segments=segments,
        )

    slug = veo_match.group("slug")
    headers = {
        **VEO_HEADERS,
        "Referer": f"https://app.veo.co/matches/{slug}/",
    }
    meta_url = f"https://app.veo.co/api/app/matches/{slug}/"
    videos_url = f"https://app.veo.co/api/app/matches/{slug}/videos/"

    logger.info("Resolving public Veo match slug='%s' (requested start_ts=%s)...", slug, start_ts)

    veo_title: str | None = None
    duration_sec: float | None = None

    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        try:
            meta_resp = client.get(meta_url, headers=headers)
            if meta_resp.status_code == 200:
                meta_json = meta_resp.json()
                raw_title = meta_json.get("title")
                if isinstance(raw_title, str) and raw_title.strip():
                    veo_title = raw_title.strip()
                raw_dur = meta_json.get("duration")
                if isinstance(raw_dur, (int, float)) and raw_dur > 0:
                    duration_sec = float(raw_dur)
        except Exception as exc:
            logger.warning("Veo metadata lookup warning for %s: %s", slug, exc)

        vid_resp = client.get(videos_url, headers=headers)
        if vid_resp.status_code == 401 or vid_resp.status_code == 403:
            raise RuntimeError(
                f"Ce match Veo ({slug}) est privé ou protégé par Veo (HTTP {vid_resp.status_code}). "
                "Passez la confidentialité du match en 'Public / Unlisted' sur Veo ou utilisez un lien direct .mp4."
            )
        vid_resp.raise_for_status()
        video_items = vid_resp.json()

    if not isinstance(video_items, list) or not video_items:
        raise RuntimeError(f"Aucun flux vidéo MP4 trouvé sur Veo pour le match '{slug}'.")

    # Select best MP4 stream (prefer 1080p standard/panorama video/mp4)
    mp4_candidates = [
        v
        for v in video_items
        if isinstance(v, dict)
        and v.get("url")
        and str(v.get("mime_type", "")).startswith("video/mp4")
    ]
    if not mp4_candidates:
        mp4_candidates = [v for v in video_items if isinstance(v, dict) and v.get("url")]
    if not mp4_candidates:
        raise RuntimeError(f"Aucune URL vidéo exploitable retournée par Veo pour '{slug}'.")

    mp4_candidates.sort(
        key=lambda v: (
            1 if v.get("render_type") == "standard" else 0,
            int(v.get("height") or 0),
        ),
        reverse=True,
    )
    chosen_url = str(mp4_candidates[0]["url"])

    # Build FFmpeg HTTP Range extraction windows:
    # 1) If user passed `#t=12:02`, analyze a crisp 30-second tactical sequence starting right at 12:02!
    # 2) If user pasted full match link without `#t=`, sample 4 tactical 8-second windows across both halves on CPU
    if clip_window_sec > 180.0:
        # Coverage mode (e.g. "first 10 minutes"): one 12s sample every 60s from the start point.
        base = start_ts if start_ts is not None else 0.0
        end = base + clip_window_sec
        if duration_sec:
            end = min(end, duration_sec - 5.0)
        segments = []
        t = base
        while t + 12.0 <= end:
            segments.append((round(t, 1), 12.0))
            t += 60.0
        if not segments:
            segments = [(max(0.0, base), 12.0)]
    elif start_ts is not None:
        safe_start = start_ts
        if duration_sec and safe_start >= duration_sec - 5.0:
            safe_start = max(0.0, duration_sec - clip_window_sec)
        segments = [(safe_start, clip_window_sec)]
    else:
        total = duration_sec or 4800.0
        if on_cpu and total > 120.0:
            # Sample 4 active in-half match windows (avoiding pre-match warmup <15m and post-match >85m)
            anchors = [0.22, 0.35, 0.56, 0.68]
            segments = [(round(total * r, 1), 9.0) for r in anchors]
        else:
            segments = [(0.0, min(total, 60.0))]

    logger.info(
        "Resolved Veo '%s' -> title=%r, duration=%ss, segments=%s",
        slug,
        veo_title,
        duration_sec,
        segments,
    )
    return ResolvedVideoSource(
        original_url=clean_url,
        stream_url=chosen_url,
        is_veo=True,
        veo_slug=slug,
        match_title=veo_title,
        total_duration_sec=duration_sec,
        start_timestamp_sec=start_ts,
        segments=segments,
    )
