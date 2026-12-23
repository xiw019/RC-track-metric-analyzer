"""Render one calibrated reference frame in local floor coordinates."""

import cv2
import numpy as np
from fastapi import HTTPException

from ...core.bird import TrackPlane
from ...core.drivable import mask_origin
from ..measurements import matrix_for
from .recording_store import Recording, RecordingStore


def overhead(store: RecordingStore, username: str, video_id: str, suggest=None):
    return recording_overhead(store, store.recording(username, video_id), suggest)


def recording_overhead(store: RecordingStore, recording: Recording, suggest=None):
    cal = recording.calibration()
    if not cal:
        raise HTTPException(422, 'Calibrate the track first.')
    try:
        with store.projection_lock:
            recording.verify_current()
            # Only the calibration image is needed to draw the track boundary.
            plane = TrackPlane(
                recording.path,
                recording.folder,
                cal,
                matrix_for(cal),
                frame_range=(cal.reference, cal.reference),
            )
            suggestion = suggest(plane) if suggest else None
            boundary = list(cal.drive_mask.outer) if cal.drive_mask else []
            if suggestion:
                boundary.extend(suggestion.outer)
            data = {'cars': []}
            plane.render(data, recording.video_id, boundary=boundary)
            recording.verify_current()
            return dict(
                data['bird'], maskOrigin=mask_origin(plane, data['bird']), suggestedLimits=suggestion
            )
    except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
        raise HTTPException(
            422, 'Check the track calibration before opening the overhead view.'
        ) from exc
