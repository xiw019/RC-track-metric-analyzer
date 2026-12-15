"""True frame count, frame rate and exact frame access for phone recordings.

Phone MOV files can have an edit list. OpenCV then reports more frames than
it can decode and a frame rate that is too low, and a seek by frame number
lands on a later frame than a sequential read gives. Speed, acceleration and
lap times all divide by the frame rate, so they need the true value.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

_PROBE = 31        # frames read to compare the reported rate with the time stamps
_TOLERANCE = .015  # the reported rate may differ this much before a full scan


@dataclass(frozen=True)
class Timeline:
    frames: int
    fps: float
    # Time of each frame in seconds, or None when the file metadata is correct.
    times: np.ndarray | None


def _seconds(cap) -> float:
    return cap.get(cv2.CAP_PROP_POS_MSEC) / 1000


@lru_cache(maxsize=16)
def _scan(path: str, modified: int, size: int) -> Timeline:
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError('Cannot decode this recording.')
        count, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        times = []
        while len(times) < _PROBE and cap.grab():
            times.append(_seconds(cap))
        span = times[-1] - times[0] if len(times) > 1 else 0
        if span <= 0 or not fps > 0 or abs((len(times) - 1) / span - fps) <= _TOLERANCE * fps:
            return Timeline(int(count), float(fps), None)
        # The metadata is wrong. Decode to the end one time, without color conversion.
        while cap.grab():
            times.append(_seconds(cap))
        times = np.array(times)
        return Timeline(len(times), float((len(times) - 1) / (times[-1] - times[0])), times)
    finally:
        cap.release()


def timeline(path: str | Path) -> Timeline:
    path = Path(path)
    stat = path.stat()
    return _scan(str(path), stat.st_mtime_ns, stat.st_size)


def frame_count(cap, path: str | Path) -> int:
    """Number of frames that a sequential read of an open recording gives."""
    try:
        return timeline(path).frames
    except (OSError, ValueError):
        return round(cap.get(cv2.CAP_PROP_FRAME_COUNT))


def seek(cap, path: str | Path, index: int) -> bool:
    """Position `cap` so that the next read gives frame `index` of a sequential read."""
    try:
        times = timeline(path).times
    except (OSError, ValueError):
        times = None
    if times is None or index <= 0:
        return bool(cap.set(cv2.CAP_PROP_POS_FRAMES, index))
    if index >= len(times):
        return False
    # Stop after frame index-1. Its time stamp separates it from frame index-2.
    after = (times[index - 2] + times[index - 1]) / 2 if index > 1 else times[0] - 1
    before = (times[index - 1] + times[index]) / 2
    for margin in (.5, 2., None):
        if margin is None or times[index - 1] <= margin:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * (times[index - 1] - margin))
        for _ in range(index + 1 if margin is None else 600):
            if not cap.grab():
                return False
            now = _seconds(cap)
            if now >= before:
                break   # the seek went past the frame: try from an earlier point
            if now >= after:
                return True
    return False
