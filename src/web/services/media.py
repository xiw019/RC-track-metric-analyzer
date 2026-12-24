from __future__ import annotations

from pathlib import Path

import numpy as np

from ...core.frame_reader import read_frames
from ...core.video_frames import video_metadata

__all__ = ["read_frame", "tracked_range", "video_metadata"]


def tracked_range(result: dict) -> tuple[int, int]:
    return result['start_frame'], result['end_frame']


def read_frame(path: Path, index: int) -> np.ndarray:
    return read_frames(path, [index], forward=0)[0]
