from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ...core.video_frames import video_metadata

__all__ = ["read_frame", "tracked_range", "video_metadata"]


def tracked_range(result: dict) -> tuple[int, int]:
    if 'start_frame' in result and 'end_frame' in result:
        return result['start_frame'], result['end_frame']
    # Older results may only have the bounds on the samples themselves.
    rows = result['cars'][0]['samples']
    return result.get('start_frame', rows[0]['frame']), result.get('end_frame', rows[-1]['frame'])


def read_frame(path: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError('Cannot seek to the requested frame.')
        ok, frame = cap.read()
        if not ok:
            raise ValueError('Frame could not be decoded.')
        return frame
    finally:
        cap.release()
