from __future__ import annotations

import json

import cv2
import numpy as np
from fastapi import HTTPException

from ...analysis.recorded import RecordedAnalysis
from ...core.bird import TrackPlane
from ...core.drivable import mask_origin
from ..measurements import analyse, matrix_for
from . import media
from .recording_store import RecordingStore


class ResultService:
    def __init__(self, store: RecordingStore):
        self.store = store

    def result_for(self, username: str, video_id: str) -> RecordedAnalysis:
        return RecordedAnalysis(self._measure(username, video_id), session_id=video_id)

    def _measure(self, username: str, video_id: str) -> dict:
        path = self.store.artifact(username, video_id, 'tracks.json')
        if not path.exists():
            raise HTTPException(404, 'No tracking results yet.')
        raw = json.loads(path.read_text(encoding='utf-8'))
        cal = self.store.calibration(username, video_id)
        if not cal:
            return analyse(raw, None, timing=self.store.timing_line(username, video_id))
        with self.store.projection_lock:
            try:
                plane = TrackPlane(
                    self.store.video(username, video_id),
                    path.parent,
                    cal,
                    matrix_for(cal),
                    frame_range=media.tracked_range(raw),
                )
            except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
                result = analyse(raw, cal)
                result['bird_error'] = _preview_error(exc)
                return result

            result = analyse(raw, cal, plane)
            try:
                plane.render(result, video_id, boundary=cal.drive_mask.outer if cal.drive_mask else [])
                result['bird']['maskOrigin'] = mask_origin(plane, result['bird'])
            except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
                # Remove incomplete display coordinates without changing measured values.
                result.pop('bird', None)
                for car in result['cars']:
                    for sample in car['samples']:
                        sample.pop('bev', None)
                result['bird_error'] = _preview_error(exc)
            return result


def _preview_error(exc):
    if isinstance(exc, ValueError):
        return str(exc)
    return 'Could not generate the overhead view. Check the video and calibration.'
