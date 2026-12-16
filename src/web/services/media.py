from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def video_metadata(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Cannot decode this recording.')
        count, fps, width, height = (
            cap.get(k)
            for k in (
                cv2.CAP_PROP_FRAME_COUNT,
                cv2.CAP_PROP_FPS,
                cv2.CAP_PROP_FRAME_WIDTH,
                cv2.CAP_PROP_FRAME_HEIGHT,
            )
        )
        if (
            count < 1
            or fps <= 0
            or width < 1
            or height < 1
            or not all(map(math.isfinite, (count, fps, width, height)))
        ):
            raise ValueError('Recording has invalid timing or dimensions.')
        return {
            'frames': int(count),
            'fps': fps,
            'width': int(width),
            'height': int(height),
            'duration': count / fps,
        }
    finally:
        cap.release()


def tracked_range(result: dict) -> tuple[int, int]:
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
