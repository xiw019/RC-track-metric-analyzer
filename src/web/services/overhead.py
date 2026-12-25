"""Render one calibrated reference frame in local floor coordinates."""

import cv2
import numpy as np
from fastapi import HTTPException

from ...core.bird import ProjectionInputs, TrackPlane
from ...core.drivable import mask_origin
from ..measurements import matrix_for
from .recording_store import Recording, RecordingStore


def overhead(store: RecordingStore, username: str, video_id: str, suggest=None):
    recording = store.recording(username, video_id)
    return recording_overhead(store, recording, recording.setup().version, suggest)


def recording_overhead(store: RecordingStore, recording: Recording, version: str | None, suggest=None):
    try:
        with store.projection_lock:
            recording.verify_current()
            # A peer can edit while the projection is queued or rendering.
            setup = recording.verify_setup(version)
            cal = setup.calibration
            if not cal:
                raise HTTPException(422, 'Calibrate the track first.')
            # Only the calibration image is needed to draw the track boundary.
            plane = TrackPlane(
                recording.path,
                recording.folder,
                cal,
                matrix_for(cal),
                frame_range=(cal.reference, cal.reference),
                inputs=ProjectionInputs(setup.lens),
            )
            suggestion = suggest(plane) if suggest else None
            boundary = list(cal.drive_mask.outer) if cal.drive_mask else []
            if suggestion:
                boundary.extend(suggestion.outer)
            if suggest:
                # Leave room to pull the outline over a lane that detection missed.
                area = np.vstack([plane.corners, *boundary])
                boundary.extend([area.min(axis=0) - 1, area.max(axis=0) + 1])
            data = {'cars': []}
            plane.render(data, recording.video_id, boundary=boundary)
            recording.verify_current()
            recording.verify_setup(version)
            return dict(
                data['bird'], maskOrigin=mask_origin(plane, data['bird']), suggestedLimits=suggestion
            )
    except (ValueError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
        raise HTTPException(
            422, 'Check the track calibration before opening the overhead view.'
        ) from exc
