"""Small, independently decodable practice clips for API and browser checks."""
import cv2
import numpy as np

from src.live.clips import Clips


def rotated_clips(store, run, start, count):
    clips = Clips(store, 'activity')
    clips.seconds = 2
    try:
        for i in range(count):
            at = start + 2 * i
            jpeg = cv2.imencode('.jpg', np.full((96, 160, 3), 40 + 100 * i, np.uint8))[1].tobytes()
            clips.frame(at, jpeg, run)
            clips.frame(at + 2 - 1 / clips.fps, jpeg, run)
    finally:
        clips.close()
    return clips.saved
