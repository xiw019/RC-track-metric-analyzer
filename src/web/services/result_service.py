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
from .recording_store import Recording, RecordingStore, ReportSource, SetupChanged
from .report_cache import ReportCache
from .report_projection import ProjectionFiles, alignment_stamp, load_projection, projection_key, save_projection


class ResultService:
    def __init__(self, store: RecordingStore):
        self.store = store
        self.cache = ReportCache()

    def result_for(self, username: str, video_id: str) -> RecordedAnalysis:
        result, _ = self.measure(self.store.recording(username, video_id))
        return RecordedAnalysis(result, report_id=video_id)

    def saved_report(self, source: ReportSource, *, prepare: bool = False) -> dict:
        try:
            raw = source.read_tracks(guard=self.store.lock)
            video = _report_video(raw, source.view)
            cal, timing = source.report_setup()
            if cal:
                try:
                    projection = load_projection(source, raw, cal)
                except HTTPException:
                    # A pinned camera preview may precede its first online report.
                    if not prepare or self.store.find_video(source.owner, source.video_id) is None:
                        raise
                    online = self.store.recording(source.owner, source.video_id)
                    if online.source != source.source:
                        raise HTTPException(409, 'The saved report does not match this Run source.')
                    self.measure(online)
                    projection = load_projection(source, raw, cal)
                result = analyse(raw, cal, projection)
            else:
                result = analyse(raw, None, timing=timing)
        except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, cv2.error) as exc:
            raise HTTPException(409, 'The saved report does not match this Run source.') from exc
        source.verify_current()
        result['video'] = dict(video, calibration=result['calibration'], timing=result.get('timing'))
        return dict(session_id=source.source.session_id, run_id=source.source.run_id, result=result)

    def measure(self, recording: Recording, *, expected: str | None = None) -> tuple[dict, ProjectionFiles | None]:
        """Return measurements with the exact geometry used for their preview."""
        cal, timing = recording.report_setup()
        if cal:
            result, products = self._project(recording, cal, expected)
        else:
            raw = recording.read_tracks(guard=self.store.lock, expected=expected)
            result = analyse(raw, None, timing=timing)
            products = None
        recording.verify_current()
        return result, products

    def _project(self, recording: Recording, cal, expected: str | None) -> tuple[dict, ProjectionFiles | None]:
        with self.store.projection_lock:
            # A newer request may have prepared offline geometry while this one waited.
            # Verify the camera and read the tracks only after taking the projection lock.
            recording.verify_current()
            with self.store.lock:
                if recording.source and recording.calibration() != cal:
                    raise SetupChanged()
            raw = recording.read_tracks(guard=self.store.lock, expected=expected)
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
                return result, None

            try:
                alignment = alignment_stamp(recording.folder)
            except OSError:
                alignment = None
            result = analyse(raw, cal, plane)
            saved = None
            if key:
                recording.verify_current()
                saved = save_projection(recording, raw, cal, key, plane.ground)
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
                return result, None
            files = ProjectionFiles(saved, *alignment) if saved and alignment and alignment[0] else None
            return result, files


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
