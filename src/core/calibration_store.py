"""Stable per-video paths for camera and homography calibration files."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re


def video_fingerprint(video_path: str | Path, sample_bytes: int = 64 * 1024) -> str:
    """Hash video size plus samples from both ends without reading the full file."""

    path = Path(video_path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    digest.update(size.to_bytes(8, byteorder="little", signed=False))
    with path.open("rb") as handle:
        digest.update(handle.read(sample_bytes))
        if size > sample_bytes:
            handle.seek(max(0, size - sample_bytes))
            digest.update(handle.read(sample_bytes))
    return digest.hexdigest()


def calibration_path(exports_dir: str | Path, video_path: str | Path) -> Path:
    """Return an isolated calibration path for the exact video content."""

    video = Path(video_path)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", video.stem).strip("._")
    safe_stem = (safe_stem or "video")[:48]
    fingerprint = video_fingerprint(video)[:12]
    return Path(exports_dir) / "calibrations" / f"{safe_stem}_{fingerprint}.json"
