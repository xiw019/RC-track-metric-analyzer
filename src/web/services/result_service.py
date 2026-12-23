from __future__ import annotations

import math

import cv2
from fastapi import HTTPException
import numpy as np

from ...analysis.recorded import RecordedAnalysis
from ...core.bird import TrackPlane
from ...core.drivable import mask_origin
from ..measurements import analyse, matrix_for
from . import media
from .recording_store import Recording, RecordingStore
from .report_projection import load_projection, projection_key, save_projection


class ResultService:
    def __init__(self, store: RecordingStore):
        self.store = store

    def result_for(self, username: str, video_id: str) -> RecordedAnalysis:
        return RecordedAnalysis(self._measure(username, video_id), report_id=video_id)

    def saved_report(self, username: str, session_id: str, run_id: str, link_id: str) -> dict:
        source = self.store.report_source(username, session_id, run_id, link_id)
        try:
            raw = source.read_tracks()
            video = _report_video(raw, source.view)
            cal = source.calibration()
            if cal:
                result = analyse(raw, cal, load_projection(source, raw, cal))
            else:
                result = analyse(raw, None, timing=source.timing_line())
        except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, cv2.error) as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc
        source.verify_binding()
        result['video'] = dict(video, calibration=result['calibration'], timing=result.get('timing'))
        return dict(session_id=session_id, run_id=run_id, result=result)

    def _measure(self, username: str, video_id: str) -> dict:
        recording = self.store.recording(username, video_id)
        raw = recording.read_tracks()
        cal = recording.calibration()
        if cal:
            result = self._project(recording, raw, cal)
        else:
            result = analyse(raw, None, timing=recording.timing_line())
        recording.verify_current()
        return result

    def _project(self, recording: Recording, raw, cal) -> dict:
        with self.store.projection_lock:
            # The Run can be removed or its media replaced while projection is busy.
            recording.verify_current()
            try:
                key = projection_key(recording, raw, cal) if recording.source else None
                plane = TrackPlane(
                    recording.path,
                    recording.folder,
                    cal,
                    matrix_for(cal),
                    frame_range=media.tracked_range(raw),
                )
            except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
                result = analyse(raw, cal)
                result['bird_error'] = _preview_error(exc)
                return result

            result = analyse(raw, cal, plane)
            if key:
                recording.verify_current()
                save_projection(recording, raw, cal, key, plane.ground)
            try:
                plane.render(result, recording.video_id, boundary=cal.drive_mask.outer if cal.drive_mask else [])
                result['bird']['maskOrigin'] = mask_origin(plane, result['bird'])
            except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
                # Remove incomplete display coordinates without changing measured values.
                result.pop('bird', None)
                for car in result['cars']:
                    for sample in car['samples']:
                        sample.pop('bev', None)
                result['bird_error'] = _preview_error(exc)
            return result


def _report_video(raw, view):
    meta = raw['video']
    fps = meta['fps']
    if (type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0
            or any(type(meta[k]) is not int or meta[k] <= 0 for k in ('width', 'height', 'frames'))
            or media.tracked_range(raw)[1] >= meta['frames'] or meta['frames'] > 2**32 - 1):
        raise ValueError('Invalid video metadata')
    return dict(meta, name=view.name, duration=meta['frames'] / fps, tracked=True,
                source_start=view.first, source_end=view.last)


def _preview_error(exc):
    if isinstance(exc, ValueError):
        return str(exc)
    return 'Could not generate the overhead view. Check the video and calibration.'
